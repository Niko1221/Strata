// src/q4lite/q4_vision.hpp - Qwen4-35B-A3B 27-Layer Vision Encoder (Qwen4-35B-A3B-Vision.strata, Gate G8).
//
// Reads VisionShard Section 3 tensors (`model.visual.*`), prepares images with Pillow-exact bicubic resampling
// (mean=0.5, std=0.5, patch=16, spatial_merge=2 -> 196 visual tokens for 448x448), runs the 27-layer ViT on GPU
// (with CPU fallback) + Qwen4's 4608 -> 4608 -> GELU(erf) -> 2048 patch merger, and builds interleaved [11,11,10]
// 3D M-RoPE position tables for image token 248056 (`<|vision_start|>` 248053, `<|vision_end|>` 248054).
#pragma once

#include "strata/ling32/ling32_vision.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::q4lite {

struct Q4VisionSpan {
    int start_pos = 0;                 // first <|image_pad|> index in expanded prompt_ids
    int n_tokens  = 0;                 // gh * gw / 4
    std::vector<float> embeds;         // [n_tokens * 2048] plain embeddings
};

class Q4Vision {
public:
    Q4Vision();
    ~Q4Vision();
    Q4Vision(const Q4Vision&) = delete;
    Q4Vision& operator=(const Q4Vision&) = delete;

    bool load(const std::string& strata_path, int device, std::string& err);
    void release();
    bool loaded() const { return loaded_; }
    uint64_t bytes() const { return total_bytes_; }
    const ling32::VisionCfg& cfg() const { return w_.c; }

    // Encode a single image file (PNG/JPEG/BMP/GIF) -> out_embeds [tokens * 2048], grid_hw = {gh, gw}
    bool encode_image(const std::string& image_path, std::vector<float>& out_embeds, std::pair<int, int>& grid_hw,
                      double& encode_ms, std::string& err, bool force_cpu = false);
    bool selfcheck_image(const std::string& image_path, std::string& err);

    // Prepare multimodal prompt: expands single <|image_pad|> placeholders if needed, builds [max_ctx * 3] M-RoPE table,
    // and returns the visual embedding spans to inject into prompt positions.
    bool prepare_prompt(const std::vector<int>& raw_ids, const std::vector<std::string>& image_paths, int max_ctx,
                        std::vector<int>& expanded_ids, std::vector<Q4VisionSpan>& spans,
                        std::vector<int32_t>& mrope_tab_3d, int& pos_delta, double& vision_ms, std::string& err);

private:
    struct Impl;
    Impl* p_ = nullptr;
    ling32::VisionWeights w_;
    std::vector<float> fc1_w_, fc1_b_, fc2_w_, fc2_b_;   // Qwen4 merger: 4608->4608 + erf GELU -> 2048
    uint64_t total_bytes_ = 0;
    int device_ = 0;
    bool loaded_ = false;
};

}  // namespace strata::q4lite
