// tools/vision/own/image_prep.h - a picture to the tower's input: decode, size, resize, normalise (own-stack phase 3).
//
// The pixels that reach the tower: Pillow-exact resizing and the Hugging Face Qwen2-VL sizing rule (the maths is in image_resize.cpp):
//   1. stb_image decodes to 8-bit RGB (JPEG, PNG, BMP, GIF first frame, ...);
//   2. the target size is "smart_resize": both sides rounded to a multiple of patch * merge, then scaled down to the largest picture of at
//      most max_pixels, or up to at least min_pixels (the limits are token counts times patch^2 * merge^2);
//   3. the picture is resized with the aspect ratio kept (bicubic, a = -0.5; ceil rounding of the resized side) into the target and centred on
//      a black canvas (the sides are rounded up; nothing is padded when the picture already has the target's shape);
//   4. (v / 255 - mean) / std per channel, planar CHW float32.
#pragma once

#include "vit_geometry.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata_vit {

struct ImageU8 {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;   // h rows of w * 3 bytes
};

struct PreparedImage {
    int w = 0, h = 0;               // the size the tower sees (multiples of patch * merge)
    std::vector<float> chw;         // 3 * h * w, normalised, channel planes
};

struct Size2 {
    int w = 0, h = 0;
    bool operator==(const Size2& o) const { return w == o.w && h == o.h; }
};

// stb_image to RGB8.  False and `err` when the bytes are not a picture stb_image reads.
bool image_decode(const uint8_t* data, size_t n, ImageU8& out, std::string& err);
bool image_load_file(const std::string& path, ImageU8& out, std::string& err);

// The HF Qwen2-VL smart_resize (legacy round-half-away-from-zero for Qwen3.8-Flash-Next compatibility)
Size2 smart_resize(int w, int h, int align, int min_pixels, int max_pixels);

// Official Hugging Face Qwen4 smart_resize: Python round() ties-to-even to `align`, then double-precision
// min_pixels / max_pixels bounds (used together with direct resize_bicubic, no black canvas padding).
Size2 smart_resize_hf(int w, int h, int align, int min_pixels, int max_pixels);

// Pillow-compatible separable bicubic (a = -0.5), 22-bit fixed point on uint8: equal to Image.resize(..., BICUBIC) byte for byte
void resize_bicubic(const ImageU8& src, ImageU8& dst, int target_w, int target_h);

// aspect kept (each side rounded up), centred on a black canvas of the target size
void resize_pad_ceil(const ImageU8& src, ImageU8& dst, Size2 target);

// The whole step 2-4 for a geometry.  min_tokens / max_tokens > 0 replace the geometry's limits (the helper's --min-tokens / --max-tokens).
// The resized picture (before the normalisation) is returned in `resized` when it is not null (for tests).
bool prepare_image(const ImageU8& src, const VitGeometry& g, int min_tokens, int max_tokens, PreparedImage& out, std::string& err,
                   ImageU8* resized = nullptr);

// the size prepare_image would give (no pixels touched)
Size2 prepared_size(int w, int h, const VitGeometry& g, int min_tokens, int max_tokens);

}  // namespace strata_vit
