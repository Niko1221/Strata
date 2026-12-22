#pragma once
// engine/src/museglimmer/glimmer_vision.hpp - Native CPU/RAM vision encoder for Muse-Glimmer 1.5 mmproj GGUF
// Supports F32, F16, BF16, Q8_0, and Q4_1 tensor layouts directly (0 bytes GPU VRAM overhead).
// F16 tensors always compute on the host path; the CUDA device GEMM takes BF16 weights only.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::glimmer {

inline constexpr int kDefaultImageSize = 896;
inline constexpr int kDefaultPatchSize = 14;
inline constexpr int kDefaultMergeSize = 2;

struct VisionImageResult {
    int n_tokens = 0;   // number of projected image tokens after 2x2 spatial merge
    int nx = 0;         // grid width after merge
    int ny = 0;         // grid height after merge
    int proj_dim = 0;   // output width (6656 for Muse-Glimmer-1.5-30B)
    std::vector<float> emb; // [n_tokens, proj_dim] row-major
};

/// A BF16 weight matrix [n_in, n_out] by float activations [T, n_in] into float rows [T, n_out], on whatever
/// device GEMM the embedding engine already carries. Set before encode; unset means the CPU path.
using VisionGemm = void (*)(const void* w_bf16, int n_in, int n_out, const float* x, int T, float* y);

class GlimmerVision {
public:
    GlimmerVision();
    ~GlimmerVision();

    bool load(const std::string& mmproj_gguf, std::string& err);
    void set_gemm(VisionGemm fn);
    bool loaded() const { return loaded_; }
    int proj_dim() const { return proj_dim_; }
    int image_size() const { return image_size_; }
    int patch_size() const { return patch_size_; }
    int merge_size() const { return merge_size_; }

    // Encode a PNG/JPEG/BMP image file into [n_tokens, proj_dim] float32 embeddings (WebP is not decoded).
    bool encode_image_file(const std::string& image_path, VisionImageResult& out, std::string& err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    VisionGemm gemm_ = nullptr;
    int proj_dim_ = 0;
    int image_size_ = kDefaultImageSize;
    int patch_size_ = kDefaultPatchSize;
    int merge_size_ = kDefaultMergeSize;
};

} // namespace strata::glimmer
