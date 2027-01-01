// tools/vision/own/image_prep.cpp - see image_prep.h
//
// smart_resize, resize_bicubic and resize_pad_ceil are in image_resize.cpp.
#include "image_prep.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#define STBI_NO_STDIO
#define STB_IMAGE_STATIC            // private to this file
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace strata_vit {

bool image_decode(const uint8_t* data, size_t n, ImageU8& out, std::string& err) {
    int nx = 0, ny = 0, nc = 0;
    if (n == 0 || n > 0x7FFFFFFFu) { err = "the picture is empty or too large"; return false; }
    // A picture with transparency goes onto white, as the model's own preparation does.  Asking for three channels only drops the alpha, and
    // the colour under a transparent pixel is mostly black: dark text on a transparent background was one black area.
    const bool alpha = stbi_info_from_memory(data, (int) n, &nx, &ny, &nc) != 0 && (nc == 2 || nc == 4);
    unsigned char* px = stbi_load_from_memory(data, (int) n, &nx, &ny, &nc, alpha ? 4 : 3);
    if (!px) { err = std::string("cannot decode the picture: ") + stbi_failure_reason(); return false; }
    out.w = nx;
    out.h = ny;
    const size_t count = (size_t) nx * ny;
    if (alpha) {
        out.rgb.resize(count * 3);
        for (size_t i = 0; i < count; ++i)
            for (int c = 0; c < 3; ++c) {
                const unsigned a = px[4 * i + 3], v = px[4 * i + c] * a + 255u * (255u - a) + 128u;
                out.rgb[3 * i + c] = (uint8_t) ((v + (v >> 8)) >> 8);   // v / 255, rounded
            }
    } else {
        out.rgb.assign(px, px + count * 3);
    }
    stbi_image_free(px);
    return true;
}

bool image_load_file(const std::string& path, ImageU8& out, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    std::vector<uint8_t> buf;
    uint8_t tmp[1 << 16];
    size_t k;
    while ((k = std::fread(tmp, 1, sizeof tmp, f)) > 0) buf.insert(buf.end(), tmp, tmp + k);
    std::fclose(f);
    return image_decode(buf.data(), buf.size(), out, err);
}

Size2 prepared_size(int w, int h, const VitGeometry& g, int min_tokens, int max_tokens) {
    const int patch_area = g.patch * g.patch * g.merge * g.merge;
    const int min_px = (min_tokens > 0 ? min_tokens : g.min_tokens) * patch_area;
    const int max_px = (max_tokens > 0 ? max_tokens : g.max_tokens) * patch_area;
    return g.hf_direct_resize ? smart_resize_hf(w, h, g.align(), min_px, max_px)
                              : smart_resize(w, h, g.align(), min_px, max_px);
}

bool prepare_image(const ImageU8& src, const VitGeometry& g, int min_tokens, int max_tokens, PreparedImage& out, std::string& err, ImageU8* resized) {
    if (src.w <= 0 || src.h <= 0 || src.rgb.size() != (size_t) src.w * src.h * 3) { err = "the picture is empty"; return false; }
    const Size2 t = prepared_size(src.w, src.h, g, min_tokens, max_tokens);
    if (t.w <= 0 || t.h <= 0) { err = "the picture has no usable size"; return false; }
    ImageU8 r;
    if (g.hf_direct_resize) resize_bicubic(src, r, t.w, t.h);
    else resize_pad_ceil(src, r, t);
    out.w = t.w;
    out.h = t.h;
    const size_t n = (size_t) t.w * t.h;
    out.chw.resize(3 * n);
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) out.chw[c * n + i] = ((float) r.rgb[i * 3 + c] / 255.0f - g.mean[c]) / g.stdv[c];
    if (resized) *resized = std::move(r);
    return true;
}

}  // namespace strata_vit
