#pragma once
// engine/src/glimmer/glimmer_vision.hpp - Native CPU/RAM vision encoder for Muse-Glimmer 1.5 mmproj GGUF
// Supports F32, F16, BF16, Q8_0, Q4_1, Q4_K (and host-dequant fallback for other formats) with 0 GPU VRAM.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::glimmer {

struct VisionImageResult {
    int n_tokens = 0;   // number of projected image tokens after 2x2 spatial merge
    int nx = 0;         // grid width after merge
    int ny = 0;         // grid height after merge
    int proj_dim = 0;   // output width (6656 for Muse-Glimmer-1.5-30B)
    std::vector<float> emb; // [n_tokens, proj_dim] row-major, after perception_emb_norm
};

class GlimmerVision {
public:
    GlimmerVision();
    ~GlimmerVision();

    bool load(const std::string& mmproj_gguf, std::string& err);
    void set_use_gpu(bool enable);
    bool use_gpu() const { return use_gpu_; }
    void release_gpu_cache();
    bool loaded() const { return loaded_; }
    int proj_dim() const { return proj_dim_; }
    int image_size() const { return image_size_; }
    int patch_size() const { return patch_size_; }
    int merge_size() const { return merge_size_; }

    // Encode an in-memory PNG/JPEG/BMP byte buffer into [n_tokens, proj_dim] float32 embeddings.
    bool encode_image_bytes(const uint8_t* data, size_t size, VisionImageResult& out, std::string& err) const;

    // Encode a PNG/JPEG/BMP image file into [n_tokens, proj_dim] float32 embeddings.
    bool encode_image_file(const std::string& image_path, VisionImageResult& out, std::string& err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    bool use_gpu_ = false;
    int proj_dim_ = 0;
    int image_size_ = 896;
    int patch_size_ = 14;
    int merge_size_ = 2;
};

} // namespace strata::glimmer
