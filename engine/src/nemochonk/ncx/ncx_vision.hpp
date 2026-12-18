// ncx_vision.hpp - Pixtral vision encoder for the NemoChonk Vision pack (NemoChonk-Nano-95B-A7B-Vision.strata).
//
// Mirrors encode_images() of nemochonk_engine_v31.py: patch_conv 14x14/14 -> ln_pre RMSNorm -> 30 x (pre-norm attention
// with 2D RoPE, 16 heads x 128 + SwiGLU FFN 6144) -> pre_mm_projector_norm -> 2x2 patch merger -> adapter
// w_in -> gelu(tanh) -> w_out. Output: [n_tokens, 3072] bf16 rows that replace the [IMG] token embeddings
// (n_tokens = (h/28)*(w/28), row-major over the merged grid; the caller inserts [IMG_BREAK] after every grid row and
// [IMG_END] at the end).
//
// Two paths with the same numerics (bf16 activations at the same rounding points as the reference, fp32 accumulate):
//   GPU: S8_K weights kept as int8 + per-64 scales in VRAM, dequantised (+inverse FWHT128) per layer into a BF16
//        scratch and applied with cuBLAS; attention with cuBLAS batched GEMMs + a softmax kernel.
//   CPU: S8_K weights kept as int8 + scales in RAM in a 16-row packed layout, multithreaded AVX2/FMA GEMM
//        (the FWHT128 is applied to the activations: W x = W' (H x)); BF16 weights packed as fp32.
// Policy (owner): cards with < 24 GB VRAM run it on the CPU, >= 24 GB (and UMA devices) on the GPU; a flag overrides
// (ncx_vision_pick_gpu).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct NcxVisionImpl;

struct NcxVision {
    NcxVision();
    ~NcxVision();
    NcxVision(const NcxVision&) = delete;
    NcxVision& operator=(const NcxVision&) = delete;

    // knobs (set before load)
    int cuda_device = 0;  // GPU path
    int threads = 0;      // CPU path worker threads (0 = all hardware threads)

    bool load(const std::string& vision_pack, bool use_gpu, std::string& err);
    // rgb_chw_normalized: [3, h, w] float, already normalised; h, w multiples of 28.
    // out_bf16: n_tokens*3072 bf16 bit patterns; grid_h = h/28, grid_w = w/28 (merged grid).
    bool encode(const float* rgb_chw_normalized, int h, int w, std::vector<uint16_t>& out_bf16, int& grid_h, int& grid_w,
                std::string& err);
    size_t vram_bytes() const;  // weights + scratch held on the GPU
    size_t ram_bytes() const;   // weights + scratch held in host RAM
    bool on_gpu() const;
    // per-stage times (ms) of the last encode: [0] patch+ln_pre, [1] 30 layers, [2] merger+adapter, [3] total
    double last_ms[4] = {0, 0, 0, 0};

    std::unique_ptr<NcxVisionImpl> impl;
};

// Owner rule: GPU when the device has >= 24 GB (cards sold as 24 GB report ~23.5 GiB, so the cut is 22 GiB) or is an
// integrated/UMA device; otherwise CPU. mode: "auto" (default), "gpu", "cpu".
bool ncx_vision_pick_gpu(const std::string& mode, int cuda_device, std::string* why = nullptr);

// Load an image file (PNG/JPEG/BMP/... via stb_image), composite alpha on white, resize (bicubic, PIL-style
// antialiased support when shrinking) to target_h x target_w and normalise with the Pixtral/CLIP mean/std.
// target_h/target_w <= 0: keep the aspect, shrink so the longer side <= max_side (1540), round each side up to a
// multiple of 28 (mistral_common ImageEncoder rule). chw receives [3, H, W]; out_h/out_w the final size.
bool ncx_load_image_rgb(const std::string& path, int target_h, int target_w, std::vector<float>& chw,
                        int* out_h = nullptr, int* out_w = nullptr, int max_side = 1540);
