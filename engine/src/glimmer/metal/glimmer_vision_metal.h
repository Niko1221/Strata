#pragma once
// engine/src/glimmer/metal/glimmer_vision_metal.h
// Cleanroom Universal ALL-GPU Dynamic Elastic Metal GPU Vision encoder for Muse-Glimmer 1.5 (50-layer ViT + GL-05 32x32 windows).
// Allocates transient layer-streaming FP16 buffers on demand (~64 MiB peak) and releases 100% on return (0 MiB idle!).

#include <cstddef>
#include <cstdint>
#include <functional>

namespace strata::glimmer::vision_metal {

struct TowerMatrix {
    const uint8_t* data = nullptr;
    int qtype = 0;
    int n_in = 0;
    int n_out = 0;
    size_t row_bytes = 0;
    const float* bias = nullptr;
};

struct TowerLayer {
    const float* ln1_w = nullptr;
    const float* ln1_b = nullptr;
    const float* ln2_w = nullptr;
    const float* ln2_b = nullptr;
    TowerMatrix q, k, v, out, ffn_up, ffn_down;
};

struct TowerView {
    int grid_w = 0;
    int grid_h = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 0;
    int n_layers = 0;
    int merge_size = 2;
    float eps = 1e-5f;
    const float* rope_cos = nullptr;
    const float* rope_sin = nullptr;
    const float* post_ln_w = nullptr;
    const float* post_ln_b = nullptr;
    const TowerLayer* layers = nullptr;
    TowerMatrix mm[3];
};

// Encodes post-pre_ln patches x[grid_w * grid_h, n_embd] -> projected embeddings out_emb[(grid_w/M)*(grid_h/M), mm[2].n_out].
// Returns false on error or cancellation; guarantees 0 bytes of retained Metal buffers after return.
bool encode_tower(const TowerView& tv, const float* x_post_preln, float* out_emb,
                  const std::function<bool()>& check_cancel);

} // namespace strata::glimmer::vision_metal
