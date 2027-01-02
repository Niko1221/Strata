// engine/src/inkling2/ink_vision.h - Lossless Inkling-2-Mini-Vision.strata (23L ViT, patch=20, 2x2 merge, axial 2D RoPE, LayerScale)
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC__) && !defined(__HIPCC__)
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#include <immintrin.h>
#define INK2V_HAVE_AVX2 1
#define INK2V_AVX2 __attribute__((target("avx2,fma")))
#elif defined(_MSC_VER) && defined(__AVX2__)
#include <immintrin.h>
#include <intrin.h>
#define INK2V_HAVE_AVX2 1
#define INK2V_AVX2
#endif
#endif

#include "ink_batch.h"
#include "ink_json.h"
#include "ink_safetensors_loader.h"
#include "strata/artifact/strata_reader.hpp"

#ifdef INKLING_DEFINE_STBI
#define STB_IMAGE_IMPLEMENTATION
#endif
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#include "../../third_party/stb/stb_image.h"

namespace ink2 {

struct VitCfg {
    int hidden = 1024;
    int inter = 4096;
    int layers = 23;
    int heads = 16;
    int head_dim = 64;
    int patch = 20;
    int merge = 2;
    int posemb_grid = 32;
    int proj_hidden = 4096;
    int out_hidden = 2304;
    float ln_eps = 1e-5f;
    float rope_theta = 10000.0f;
    int image_token = 200054;
    int min_side = 40;
    int max_side = 4096;
    int64_t max_pixels = 4096LL * 4096LL;
};

struct VitTensor {
    int fmt = F_BF16;
    std::vector<int64_t> shape;
    uint64_t off = 0;
    uint64_t bytes = 0;
    std::string shard_path;  // populated for HF safetensors vision sources
};

struct VisionShardInfo {
    VitCfg c;
    std::unordered_map<std::string, VitTensor> T;
    uint64_t sec1_off = 0;
    uint64_t sec1_len = 0;
    std::string path;
    bool is_safetensors = false;

    const VitTensor* find(const std::string& n) const {
        auto it = T.find(n);
        return it == T.end() ? nullptr : &it->second;
    }
};

struct ImageRec {
    int orig_w = 0, orig_h = 0;
    int padded_w = 0, padded_h = 0;   // multiples of patch*merge (40)
    int grid_h = 0, grid_w = 0;       // in merged LM tokens (= padded_h/40, padded_w/40)
    // Normalized float pixels in [-1, 1], shape [grid_h * grid_w, 40, 40, 3]
    std::vector<float> pixel_values;
    std::string file;

    int num_lm_tokens() const noexcept { return grid_h * grid_w; }
};

inline std::string pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() &&
            std::isxdigit(static_cast<unsigned char>(s[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            o += static_cast<char>(std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16));
            i += 2;
        } else {
            o += s[i];
        }
    }
    return o;
}

// Probe Inkling-2-Mini-Vision.strata OR HF safetensors (model.visual.*) without loading weights into RAM/VRAM
inline bool vision_probe(const std::string& path, VisionShardInfo& vi, std::string& err) {
    vi = VisionShardInfo{};
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        const bool is_st = fs::is_directory(path, ec) ||
            (path.size() >= 12 && path.substr(path.size() - 12) == ".safetensors") ||
            (path.size() >= 29 && path.substr(path.size() - 29) == "model.safetensors.index.json");
        if (is_st) {
            std::string base_dir = path;
            std::vector<std::string> shards;
            if (fs::is_directory(path, ec)) {
                fs::path idx_p = fs::path(path) / "model.safetensors.index.json";
                if (fs::is_regular_file(idx_p, ec)) {
                    std::string txt;
                    if (detail::read_file_text(idx_p.string(), txt)) {
                        try {
                            JVal j = json_parse(txt);
                            if (const JVal* wm = j.get("weight_map")) {
                                std::unordered_map<std::string, bool> seen;
                                for (const auto& kv : wm->o) {
                                    if (kv.first.rfind("model.visual.", 0) == 0 && kv.second.t == JVal::STR) {
                                        std::string sp = (fs::path(path) / kv.second.s).string();
                                        if (!seen[sp]) { seen[sp] = true; shards.push_back(sp); }
                                    }
                                }
                            }
                        } catch (...) {}
                    }
                }
                if (shards.empty()) {
                    for (const auto& ent : fs::directory_iterator(path, ec)) {
                        if (!ent.is_regular_file(ec)) continue;
                        auto fn = ent.path().filename().string();
                        if (fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors" && fn != "mtp.safetensors") {
                            shards.push_back(ent.path().string());
                        }
                    }
                }
                std::sort(shards.begin(), shards.end());
            } else {
                fs::path fp(path);
                base_dir = fp.parent_path().empty() ? "." : fp.parent_path().string();
                if (fp.filename().string() == "model.safetensors.index.json") {
                    return vision_probe(base_dir, vi, err);
                }
                shards.push_back(path);
            }
            std::string cfg_txt;
            if (detail::read_file_text((fs::path(base_dir) / "config.json").string(), cfg_txt)) {
                try {
                    JVal j = json_parse(cfg_txt);
                    if (const JVal* vc = j.get("vision_config")) {
                        VitCfg& c = vi.c;
                        if (const JVal* v = vc->get("hidden_size")) c.hidden = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("num_hidden_layers")) c.layers = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("num_attention_heads")) c.heads = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("native_patch_size")) c.patch = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("patch_size")) c.patch = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("adapter_merge_size")) c.merge = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("spatial_merge_size")) c.merge = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("posemb_grid_size")) c.posemb_grid = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("projection_hidden_dim")) c.proj_hidden = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("text_hidden_size")) c.out_hidden = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("layer_norm_eps")) c.ln_eps = static_cast<float>(v->f());
                        if (const JVal* v = vc->get("mlp_ratio")) c.inter = static_cast<int>(c.hidden * v->f());
                        c.head_dim = c.hidden / c.heads;
                    }
                } catch (...) {}
            }
            for (const auto& sp : shards) {
                strata::image::StFile st;
                std::string se = strata::image::st_read_header(sp, st);
                if (!se.empty()) {
                    err = "safetensors vision header: " + se;
                    return false;
                }
                for (const auto& kv : st.tensors) {
                    if (kv.first.rfind("model.visual.", 0) != 0) continue;
                    VitTensor vt;
                    vt.fmt = (kv.second.dtype == "F32") ? F_F32 : (kv.second.dtype == "F16" ? F_F16 : F_BF16);
                    vt.shape = kv.second.shape;
                    vt.off = st.data_start + kv.second.begin;
                    vt.bytes = kv.second.end - kv.second.begin;
                    vt.shard_path = sp;
                    vi.T[kv.first] = std::move(vt);
                }
            }
            vi.path = path;
            vi.is_safetensors = true;
            const char* req[] = {
                "model.visual.backbone.embeddings.patch_embedding.weight",
                "model.visual.backbone.embeddings.position_embedding",
                "model.visual.backbone.embeddings.class_embedding",
                "model.visual.backbone.embeddings.cls_position_embedding",
                "model.visual.backbone.ln_pre.weight",
                "model.visual.proj_in.weight",
                "model.visual.proj_out.weight",
            };
            for (const char* k : req) {
                if (!vi.T.count(k)) {
                    err = std::string("safetensors vision missing tensor ") + k;
                    return false;
                }
            }
            return true;
        }
    }

    strata::artifact::StrataFileReader rd;
    if (!rd.open(path, err)) return false;
    // header profile VisionShard, or a manifest that says arch = inkling2_vision (the 16 KiB-aligned shard)
    if (!rd.is_vision_shard()) {
        err = "not a Vision shard (profile " + std::to_string(static_cast<int>(rd.header().profile)) + ")";
        return false;
    }
    try {
        JVal m = json_parse(rd.manifest_json());
        if (const JVal* vc = m.get("vision_config")) {
            VitCfg& c = vi.c;
            if (const JVal* v = vc->get("hidden_size")) c.hidden = static_cast<int>(v->i());
            if (const JVal* v = vc->get("num_hidden_layers")) c.layers = static_cast<int>(v->i());
            if (const JVal* v = vc->get("num_attention_heads")) c.heads = static_cast<int>(v->i());
            if (const JVal* v = vc->get("native_patch_size")) c.patch = static_cast<int>(v->i());
            if (const JVal* v = vc->get("patch_size")) c.patch = static_cast<int>(v->i());
            if (const JVal* v = vc->get("adapter_merge_size")) c.merge = static_cast<int>(v->i());
            if (const JVal* v = vc->get("spatial_merge_size")) c.merge = static_cast<int>(v->i());
            if (const JVal* v = vc->get("posemb_grid_size")) c.posemb_grid = static_cast<int>(v->i());
            if (const JVal* v = vc->get("projection_hidden_dim")) c.proj_hidden = static_cast<int>(v->i());
            if (const JVal* v = vc->get("text_hidden_size")) c.out_hidden = static_cast<int>(v->i());
            if (const JVal* v = vc->get("layer_norm_eps")) c.ln_eps = static_cast<float>(v->f());
            if (const JVal* v = vc->get("mlp_ratio")) c.inter = static_cast<int>(c.hidden * v->f());
            c.head_dim = c.hidden / c.heads;
        }
        for (const JVal& t : m.at("tensors").a) {
            VitTensor vt;
            vt.fmt = fmt_from_str(t.at("dtype").str());
            if (vt.fmt < 0) {
                err = "unsupported vision tensor dtype " + t.at("dtype").str();
                return false;
            }
            for (const JVal& s : t.at("shape").a) vt.shape.push_back(s.i());
            vt.off = static_cast<uint64_t>(t.at("offset").i());
            vt.bytes = static_cast<uint64_t>(t.at("bytes").i());
            vi.T[t.at("name").str()] = std::move(vt);
        }
    } catch (const std::exception& e) {
        err = std::string("vision manifest: ") + e.what();
        return false;
    }
    vi.sec1_off = rd.header().sections[1].file_offset;
    vi.sec1_len = rd.header().sections[1].byte_length;
    vi.path = path;
    const char* req[] = {
        "model.visual.backbone.embeddings.patch_embedding.weight",
        "model.visual.backbone.embeddings.position_embedding",
        "model.visual.backbone.embeddings.class_embedding",
        "model.visual.backbone.embeddings.cls_position_embedding",
        "model.visual.backbone.ln_pre.weight",
        "model.visual.proj_in.weight",
        "model.visual.proj_out.weight",
    };
    for (const char* k : req) {
        if (!vi.T.count(k)) {
            err = std::string("vision shard missing tensor ") + k;
            return false;
        }
    }
    return true;
}

// Decode PNG/JPEG/BMP/GIF, composite RGBA onto Inkling2 8x8 checkerboard (204/153), clamp to [40..max_side],
// pad to multiple of 40 with fill=-1.0 (0..255 scale), normalize (x/255 - 0.5)/0.5, and tile into [grid_h*grid_w, 40, 40, 3].
inline bool prepare_picture(const std::string& path, const VitCfg& cfg, ImageRec& rec, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open image " + path;
        return false;
    }
    std::vector<uint8_t> buf;
    uint8_t tmp[65536];
    size_t nr = 0;
    while ((nr = std::fread(tmp, 1, sizeof(tmp), f)) > 0) buf.insert(buf.end(), tmp, tmp + nr);
    std::fclose(f);

    int w = 0, h = 0, comp = 0;
    uint8_t* rgba = stbi_load_from_memory(buf.data(), static_cast<int>(buf.size()), &w, &h, &comp, 4);
    if (!rgba) {
        err = std::string("cannot decode image ") + path + ": " + stbi_failure_reason();
        return false;
    }
    if (w < 1 || h < 1) {
        stbi_image_free(rgba);
        err = "empty image dimensions";
        return false;
    }

    // 1. RGBA -> RGB using Inkling2ImageProcessor's exact 8x8 checkerboard (204 / 153)
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i4 = (static_cast<size_t>(y) * w + x) * 4;
            const size_t i3 = (static_cast<size_t>(y) * w + x) * 3;
            const int a = rgba[i4 + 3];
            if (a == 255) {
                rgb[i3 + 0] = rgba[i4 + 0];
                rgb[i3 + 1] = rgba[i4 + 1];
                rgb[i3 + 2] = rgba[i4 + 2];
            } else {
                const int bg = (((y / 8) + (x / 8)) % 2 == 0) ? 204 : 153;
                for (int c = 0; c < 3; ++c) {
                    rgb[i3 + c] = static_cast<uint8_t>((rgba[i4 + c] * a + bg * (255 - a) + 127) / 255);
                }
            }
        }
    }
    stbi_image_free(rgba);

    // 2. Downscale proportionally only if exceeding max_side (4096) or max_pixels
    int sw = w, sh = h;
    if (sw > cfg.max_side || sh > cfg.max_side || static_cast<int64_t>(sw) * sh > cfg.max_pixels) {
        double s = 1.0;
        if (sw > cfg.max_side) s = std::min(s, static_cast<double>(cfg.max_side) / sw);
        if (sh > cfg.max_side) s = std::min(s, static_cast<double>(cfg.max_side) / sh);
        if (static_cast<int64_t>(sw) * sh > cfg.max_pixels) {
            s = std::min(s, std::sqrt(static_cast<double>(cfg.max_pixels) / (static_cast<double>(sw) * sh)));
        }
        int nw = std::max(1, static_cast<int>(std::floor(sw * s)));
        int nh = std::max(1, static_cast<int>(std::floor(sh * s)));
        std::vector<uint8_t> resized(static_cast<size_t>(nw) * nh * 3);
        for (int y = 0; y < nh; ++y) {
            float fy = (y + 0.5f) * (static_cast<float>(sh) / nh) - 0.5f;
            int y0 = std::max(0, std::min(sh - 1, static_cast<int>(std::floor(fy))));
            int y1 = std::min(sh - 1, y0 + 1);
            float wy = std::max(0.0f, std::min(1.0f, fy - y0));
            for (int x = 0; x < nw; ++x) {
                float fx = (x + 0.5f) * (static_cast<float>(sw) / nw) - 0.5f;
                int x0 = std::max(0, std::min(sw - 1, static_cast<int>(std::floor(fx))));
                int x1 = std::min(sw - 1, x0 + 1);
                float wx = std::max(0.0f, std::min(1.0f, fx - x0));
                for (int c = 0; c < 3; ++c) {
                    float v00 = rgb[(static_cast<size_t>(y0) * sw + x0) * 3 + c];
                    float v01 = rgb[(static_cast<size_t>(y0) * sw + x1) * 3 + c];
                    float v10 = rgb[(static_cast<size_t>(y1) * sw + x0) * 3 + c];
                    float v11 = rgb[(static_cast<size_t>(y1) * sw + x1) * 3 + c];
                    float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
                    resized[(static_cast<size_t>(y) * nw + x) * 3 + c] =
                        static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, std::round(v))));
                }
            }
        }
        rgb.swap(resized);
        sw = nw;
        sh = nh;
    }

    // 3. Pad to multiple of cell = patch * merge (40) with fill_value = -1.0 on 0..255 scale, then (x/255 - 0.5)/0.5
    const int cell = cfg.patch * cfg.merge;  // 40
    const int rows = std::max(1, (sh + cell - 1) / cell);
    const int cols = std::max(1, (sw + cell - 1) / cell);
    const int ph = rows * cell;
    const int pw = cols * cell;
    const float pad_norm = (-1.0f / 255.0f - 0.5f) / 0.5f;

    rec.orig_w = sw;
    rec.orig_h = sh;
    rec.padded_w = pw;
    rec.padded_h = ph;
    rec.grid_h = rows;
    rec.grid_w = cols;
    rec.file = path;
    rec.pixel_values.assign(static_cast<size_t>(rows) * cols * cell * cell * 3, pad_norm);

    for (int y = 0; y < sh; ++y) {
        const int gr = y / cell;
        const int ly = y % cell;
        for (int x = 0; x < sw; ++x) {
            const int gc = x / cell;
            const int lx = x % cell;
            const size_t tok = static_cast<size_t>(gr) * cols + gc;
            const size_t dst_off = ((tok * cell + ly) * cell + lx) * 3;
            const size_t src_off = (static_cast<size_t>(y) * sw + x) * 3;
            for (int c = 0; c < 3; ++c) {
                rec.pixel_values[dst_off + c] = (static_cast<float>(rgb[src_off + c]) / 255.0f - 0.5f) / 0.5f;
            }
        }
    }
    return true;
}

// Expand each single image placeholder (200054) into grid_h * grid_w consecutive image placeholders
inline bool expand_image_pads(
    const std::vector<int32_t>& ids,
    int image_token,
    const std::vector<ImageRec>& recs,
    std::vector<int32_t>& out_ids,
    std::vector<int32_t>& out_img_idx,
    std::string& err) {
    size_t pads = 0;
    for (int32_t t : ids) pads += (t == image_token);
    if (pads != recs.size()) {
        err = std::to_string(recs.size()) + " image file(s) for " + std::to_string(pads) + " image placeholder(s)";
        return false;
    }
    out_ids.clear();
    out_img_idx.clear();
    size_t k = 0;
    int32_t row_cursor = 0;
    for (int32_t t : ids) {
        if (t != image_token) {
            out_ids.push_back(t);
            out_img_idx.push_back(-1);
        } else {
            const int n = recs[k].num_lm_tokens();
            for (int i = 0; i < n; ++i) {
                out_ids.push_back(image_token);
                out_img_idx.push_back(row_cursor++);
            }
            ++k;
        }
    }
    return true;
}

// ---- Exact CPU 23-Layer Inkling2VisionModel (reference & universal fallback; GPU backends may override encode_image) ----
class CpuVisionEncoder {
public:
    bool loaded = false;
    VisionShardInfo info;

    bool load(const std::string& path, std::string& err) {
        if (loaded && info.path == path) return true;
        if (!vision_probe(path, info, err)) return false;
        weights_.clear();
        if (info.is_safetensors) {
            for (const auto& kv : info.T) {
                const auto& vt = kv.second;
                size_t n = 1;
                for (int64_t d : vt.shape) n *= static_cast<size_t>(d);
                std::vector<uint8_t> raw(vt.bytes);
                if (!detail::read_slice_from_file(vt.shard_path, vt.off, raw.data(), static_cast<size_t>(vt.bytes), err)) return false;
                std::vector<float> w(n);
                if (vt.fmt == F_BF16) {
                    const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
                    for (size_t i = 0; i < n; ++i) w[i] = bf16_to_f32(p[i]);
                } else if (vt.fmt == F_F16) {
                    const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
                    for (size_t i = 0; i < n; ++i) w[i] = fp16_to_f32(p[i]);
                } else {
                    std::memcpy(w.data(), raw.data(), n * sizeof(float));
                }
                weights_[kv.first] = std::move(w);
            }
            loaded = true;
            return true;
        }
        strata::artifact::StrataFileReader rd;
        if (!rd.open(path, err)) return false;
        std::vector<uint8_t> s1;
        if (!rd.read_section(1, s1, err)) return false;
        weights_.clear();
        for (const auto& kv : info.T) {
            const auto& vt = kv.second;
            size_t n = 1;
            for (int64_t d : vt.shape) n *= static_cast<size_t>(d);
            std::vector<float> w(n);
            const uint8_t* src = s1.data() + vt.off;
            if (vt.fmt == F_BF16) {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
                for (size_t i = 0; i < n; ++i) w[i] = bf16_to_f32(p[i]);
            } else if (vt.fmt == F_F16) {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
                for (size_t i = 0; i < n; ++i) w[i] = fp16_to_f32(p[i]);
            } else {
                std::memcpy(w.data(), src, n * sizeof(float));
            }
            weights_[kv.first] = std::move(w);
        }
        loaded = true;
        return true;
    }

    // Encode one prepared ImageRec -> [grid_h * grid_w, 2304] FP32 embeddings (bypasses LLM embed_norm!)
    // Enforces a 70% CPU thread cap on OpenMP loops so CPU fallback never starves the system/UI.
    bool encode(const ImageRec& img, std::vector<float>& out, std::string& err,
                const std::function<bool()>& cancelled = {}) const {
        if (!loaded) {
            err = "vision encoder not loaded";
            return false;
        }
        if (cancelled && cancelled()) { err = "cancelled"; return false; }
        const int n_thr = cpu_vision_threads(); (void)n_thr;
        const VitCfg& c = info.c;
        const int merge = c.merge;       // 2
        const int patch = c.patch;       // 20
        const int cell = patch * merge;  // 40
        const int n_tok = img.num_lm_tokens();
        const int ph = img.grid_h * merge;
        const int pw = img.grid_w * merge;
        const int n_patches = ph * pw;
        const int S = n_patches + 1;     // CLS at index 0, patches at 1..n_patches
        const int D = c.hidden;          // 1024
        const int H = c.heads;           // 16
        const int hd = c.head_dim;       // 64

        auto W = [&](const std::string& name) -> const float* {
            auto it = weights_.find(name);
            return it == weights_.end() ? nullptr : it->second.data();
        };

        // 1. Patchify [n_tok, merge, patch, merge, patch, 3] -> transpose(2,3) -> [n_patches, 1200]
        // Patch order inside each merged cell (gr, gc): (mr=0,mc=0), (mr=0,mc=1), (mr=1,mc=0), (mr=1,mc=1)
        const int patch_in = 3 * patch * patch;  // 1200
        std::vector<float> patch_buf(static_cast<size_t>(n_patches) * patch_in);
        std::vector<int> pos_h(S, 0), pos_w(S, 0);
        int pi = 0;
        for (int gr = 0; gr < img.grid_h; ++gr) {
            for (int gc = 0; gc < img.grid_w; ++gc) {
                const size_t tok = static_cast<size_t>(gr) * img.grid_w + gc;
                const float* cell_px = img.pixel_values.data() + tok * cell * cell * 3;
                for (int mr = 0; mr < merge; ++mr) {
                    for (int mc = 0; mc < merge; ++mc) {
                        float* dst = patch_buf.data() + static_cast<size_t>(pi) * patch_in;
                        int idx = 0;
                        for (int py = 0; py < patch; ++py) {
                            const int ly = mr * patch + py;
                            for (int px = 0; px < patch; ++px) {
                                const int lx = mc * patch + px;
                                const float* rgb = cell_px + (static_cast<size_t>(ly) * cell + lx) * 3;
                                dst[idx++] = rgb[0];
                                dst[idx++] = rgb[1];
                                dst[idx++] = rgb[2];
                            }
                        }
                        pos_h[pi + 1] = gr * merge + mr + 1;  // 1-indexed for patches, 0 for CLS
                        pos_w[pi + 1] = gc * merge + mc + 1;
                        ++pi;
                    }
                }
            }
        }

        // 2. Patch linear embedding + bilinearly interpolated 32x32 position_embedding + CLS token
        std::vector<float> cur(static_cast<size_t>(S) * D, 0.0f);
        const float* w_cls = W("model.visual.backbone.embeddings.class_embedding");
        const float* w_cls_pos = W("model.visual.backbone.embeddings.cls_position_embedding");
        const float* w_patch = W("model.visual.backbone.embeddings.patch_embedding.weight");
        const float* w_pos = W("model.visual.backbone.embeddings.position_embedding");
        for (int d = 0; d < D; ++d) cur[d] = w_cls[d] + w_cls_pos[d];

        const int G = c.posemb_grid;  // 32
        linear_bias(patch_buf.data(), w_patch, nullptr, cur.data() + D, n_patches, D, patch_in);
        #pragma omp parallel for schedule(static) num_threads(n_thr)
        for (int p = 0; p < n_patches; ++p) {
            float* dst = cur.data() + static_cast<size_t>(p + 1) * D;
            // Bilinear interpolation (align_corners=False) from [G, G] to [ph, pw]
            const float y = (static_cast<float>(pos_h[p + 1] - 1) + 0.5f) * (static_cast<float>(G) / ph) - 0.5f;
            const float x = (static_cast<float>(pos_w[p + 1] - 1) + 0.5f) * (static_cast<float>(G) / pw) - 0.5f;
            const int y0 = (std::max)(0, (std::min)(G - 1, static_cast<int>(std::floor(y))));
            const int y1 = (std::min)(G - 1, y0 + 1);
            const int x0 = (std::max)(0, (std::min)(G - 1, static_cast<int>(std::floor(x))));
            const int x1 = (std::min)(G - 1, x0 + 1);
            const float wy = (std::max)(0.0f, (std::min)(1.0f, y - y0));
            const float wx = (std::max)(0.0f, (std::min)(1.0f, x - x0));
            const float w00 = (1.0f - wy) * (1.0f - wx);
            const float w01 = (1.0f - wy) * wx;
            const float w10 = wy * (1.0f - wx);
            const float w11 = wy * wx;
            const float* p00 = w_pos + (static_cast<size_t>(y0) * G + x0) * D;
            const float* p01 = w_pos + (static_cast<size_t>(y0) * G + x1) * D;
            const float* p10 = w_pos + (static_cast<size_t>(y1) * G + x0) * D;
            const float* p11 = w_pos + (static_cast<size_t>(y1) * G + x1) * D;
            for (int d = 0; d < D; ++d) {
                dst[d] += w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
            }
        }

        // 3. Pre-LayerNorm
        layer_norm_rows(cur.data(), W("model.visual.backbone.ln_pre.weight"), W("model.visual.backbone.ln_pre.bias"), S, D, c.ln_eps);

        // 4. Axial 2D RoPE cos/sin table [S, hd]: [w_freqs, h_freqs] interleaved pairwise
        const int sp_dim = hd / 2;  // 32
        const int n_freq = sp_dim / 2;  // 16
        std::vector<float> inv_freq(n_freq);
        for (int i = 0; i < n_freq; ++i) {
            inv_freq[i] = 1.0f / std::pow(c.rope_theta, static_cast<float>(2 * i) / sp_dim);
        }
        std::vector<float> rope_cos(static_cast<size_t>(S) * hd);
        std::vector<float> rope_sin(static_cast<size_t>(S) * hd);
        for (int t = 0; t < S; ++t) {
            float* rc = rope_cos.data() + static_cast<size_t>(t) * hd;
            float* rs = rope_sin.data() + static_cast<size_t>(t) * hd;
            for (int i = 0; i < n_freq; ++i) {
                float aw = static_cast<float>(pos_w[t]) * inv_freq[i];
                float ah = static_cast<float>(pos_h[t]) * inv_freq[i];
                rc[2 * i] = rc[2 * i + 1] = std::cos(aw);
                rs[2 * i] = rs[2 * i + 1] = std::sin(aw);
                rc[sp_dim + 2 * i] = rc[sp_dim + 2 * i + 1] = std::cos(ah);
                rs[sp_dim + 2 * i] = rs[sp_dim + 2 * i + 1] = std::sin(ah);
            }
        }

        // 5. 23 ViT Layers (Pre-LN + Self-Attn w/ Axial 2D RoPE + LayerScale ls_1 + Pre-LN + GELU MLP + ls_2)
        std::vector<float> norm(static_cast<size_t>(S) * D);
        std::vector<float> q(static_cast<size_t>(S) * D), k(static_cast<size_t>(S) * D), v(static_cast<size_t>(S) * D);
        std::vector<float> attn_out(static_cast<size_t>(S) * D), proj(static_cast<size_t>(S) * D);
        std::vector<float> mlp_h(static_cast<size_t>(S) * c.inter);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        for (int il = 0; il < c.layers; ++il) {
            if (cancelled && cancelled()) { err = "cancelled"; return false; }
            const std::string p = "model.visual.backbone.layers." + std::to_string(il);
            std::memcpy(norm.data(), cur.data(), cur.size() * sizeof(float));
            layer_norm_rows(norm.data(), W(p + ".ln_1.weight"), W(p + ".ln_1.bias"), S, D, c.ln_eps);

            linear_bias(norm.data(), W(p + ".self_attn.q_proj.weight"), W(p + ".self_attn.q_proj.bias"), q.data(), S, D, D);
            linear_bias(norm.data(), W(p + ".self_attn.k_proj.weight"), W(p + ".self_attn.k_proj.bias"), k.data(), S, D, D);
            linear_bias(norm.data(), W(p + ".self_attn.v_proj.weight"), W(p + ".self_attn.v_proj.bias"), v.data(), S, D, D);

            // Apply pairwise axial 2D RoPE to Q and K
            #pragma omp parallel for schedule(static) num_threads(n_thr)
            for (int t = 0; t < S; ++t) {
                const float* rc = rope_cos.data() + static_cast<size_t>(t) * hd;
                const float* rs = rope_sin.data() + static_cast<size_t>(t) * hd;
                for (int h = 0; h < H; ++h) {
                    float* qh = q.data() + (static_cast<size_t>(t) * H + h) * hd;
                    float* kh = k.data() + (static_cast<size_t>(t) * H + h) * hd;
                    for (int j = 0; j < hd; j += 2) {
                        float q0 = qh[j], q1 = qh[j + 1];
                        qh[j]     = q0 * rc[j] - q1 * rs[j];
                        qh[j + 1] = q1 * rc[j + 1] + q0 * rs[j + 1];
                        float k0 = kh[j], k1 = kh[j + 1];
                        kh[j]     = k0 * rc[j] - k1 * rs[j];
                        kh[j + 1] = k1 * rc[j + 1] + k0 * rs[j + 1];
                    }
                }
            }

            // Full non-causal self-attention across all S tokens
            const bool use_avx2 = cpu_has_avx2_fma();
            #pragma omp parallel num_threads(n_thr)
            {
                std::vector<float> sc(static_cast<size_t>(S));
                #pragma omp for schedule(static)
                for (int qi = 0; qi < S; ++qi) {
                    for (int h = 0; h < H; ++h) {
                        const float* qv = q.data() + (static_cast<size_t>(qi) * H + h) * hd;
                        float* ov = attn_out.data() + (static_cast<size_t>(qi) * H + h) * hd;
#ifdef INK2V_HAVE_AVX2
                        if (use_avx2) {
                            attn_head_avx2(qv, k.data() + static_cast<size_t>(h) * hd,
                                           v.data() + static_cast<size_t>(h) * hd,
                                           S, D, hd, attn_scale, sc.data(), ov);
                            continue;
                        }
#else
                        (void)use_avx2;
#endif
                        float mx = -INFINITY;
                        for (int ki = 0; ki < S; ++ki) {
                            const float* kv = k.data() + (static_cast<size_t>(ki) * H + h) * hd;
                            float dot = 0.0f;
                            for (int j = 0; j < hd; ++j) dot += qv[j] * kv[j];
                            sc[ki] = dot * attn_scale;
                            if (sc[ki] > mx) mx = sc[ki];
                        }
                        float sum = 0.0f;
                        for (int ki = 0; ki < S; ++ki) { sc[ki] = std::exp(sc[ki] - mx); sum += sc[ki]; }
                        const float inv = 1.0f / sum;
                        std::memset(ov, 0, static_cast<size_t>(hd) * sizeof(float));
                        for (int ki = 0; ki < S; ++ki) {
                            const float prob = sc[ki] * inv;
                            const float* vv = v.data() + (static_cast<size_t>(ki) * H + h) * hd;
                            for (int j = 0; j < hd; ++j) ov[j] += prob * vv[j];
                        }
                    }
                }
            }

            linear_bias(attn_out.data(), W(p + ".self_attn.out_proj.weight"), W(p + ".self_attn.out_proj.bias"), proj.data(), S, D, D);
            const float* ls1 = W(p + ".ls_1.gamma");
            #pragma omp parallel for schedule(static) num_threads(n_thr)
            for (int t = 0; t < S; ++t) {
                float* ct = cur.data() + static_cast<size_t>(t) * D;
                const float* pt = proj.data() + static_cast<size_t>(t) * D;
                for (int d = 0; d < D; ++d) ct[d] += ls1[d] * pt[d];
            }

            // MLP sublayer
            std::memcpy(norm.data(), cur.data(), cur.size() * sizeof(float));
            layer_norm_rows(norm.data(), W(p + ".ln_2.weight"), W(p + ".ln_2.bias"), S, D, c.ln_eps);
            linear_bias(norm.data(), W(p + ".mlp.c_fc.weight"), W(p + ".mlp.c_fc.bias"), mlp_h.data(), S, c.inter, D);
            const int64_t mlp_n = static_cast<int64_t>(mlp_h.size());
            #pragma omp parallel for schedule(static) num_threads(n_thr)
            for (int64_t idx = 0; idx < mlp_n; ++idx) mlp_h[static_cast<size_t>(idx)] = gelu_exact(mlp_h[static_cast<size_t>(idx)]);
            linear_bias(mlp_h.data(), W(p + ".mlp.c_proj.weight"), W(p + ".mlp.c_proj.bias"), proj.data(), S, D, c.inter);
            const float* ls2 = W(p + ".ls_2.gamma");
            #pragma omp parallel for schedule(static) num_threads(n_thr)
            for (int t = 0; t < S; ++t) {
                float* ct = cur.data() + static_cast<size_t>(t) * D;
                const float* pt = proj.data() + static_cast<size_t>(t) * D;
                for (int d = 0; d < D; ++d) ct[d] += ls2[d] * pt[d];
            }
        }

        // 6. Drop CLS (index 0), merge 2x2 patches [n_tok, 4096] -> proj_in [4096,4096] -> GELU -> proj_out [2304,4096]
        if (cancelled && cancelled()) { err = "cancelled"; return false; }
        const int merged_dim = merge * merge * D;  // 4096
        const float* patch_states = cur.data() + D;  // already in [n_tok, merge*merge, D] raster order!
        std::vector<float> mid(static_cast<size_t>(n_tok) * c.proj_hidden);
        linear_bias(patch_states, W("model.visual.proj_in.weight"), nullptr, mid.data(), n_tok, c.proj_hidden, merged_dim);
        const int64_t mid_n = static_cast<int64_t>(mid.size());
        #pragma omp parallel for schedule(static) num_threads(n_thr)
        for (int64_t idx = 0; idx < mid_n; ++idx) mid[static_cast<size_t>(idx)] = gelu_exact(mid[static_cast<size_t>(idx)]);
        out.resize(static_cast<size_t>(n_tok) * c.out_hidden);
        linear_bias(mid.data(), W("model.visual.proj_out.weight"), nullptr, out.data(), n_tok, c.out_hidden, c.proj_hidden);
        return true;
    }

private:
    std::unordered_map<std::string, std::vector<float>> weights_;

    static inline float gelu_exact(float x) noexcept {
        return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
    }

    static inline int cpu_vision_threads() noexcept {
#ifdef _OPENMP
        const int mx = omp_get_max_threads();
        return (std::max)(1, static_cast<int>(mx * 0.70));
#else
        return 1;
#endif
    }

    static inline bool cpu_has_avx2_fma() noexcept {
#ifdef INK2V_HAVE_AVX2
        static const bool ok = []() noexcept -> bool {
#if defined(_MSC_VER)
            int info[4] = {};
            __cpuid(info, 1);
            const unsigned ecx = static_cast<unsigned>(info[2]);
            if ((ecx & ((1u << 27) | (1u << 28) | (1u << 12))) != ((1u << 27) | (1u << 28) | (1u << 12))) return false;
            if ((_xgetbv(0) & 0x6ull) != 0x6ull) return false;
            __cpuidex(info, 7, 0);
            return (static_cast<unsigned>(info[1]) & (1u << 5)) != 0;
#else
            unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
            if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
            if ((ecx & ((1u << 27) | (1u << 28) | (1u << 12))) != ((1u << 27) | (1u << 28) | (1u << 12))) return false;
            unsigned xlo = 0, xhi = 0;
            __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
            if ((xlo & 0x6u) != 0x6u) return false;
            if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
            return (ebx & (1u << 5)) != 0;
#endif
        }();
        return ok;
#else
        return false;
#endif
    }

#ifdef INK2V_HAVE_AVX2
    // Operand order (x second) preserves NaN through x86 vmaxps/vminps.
    INK2V_AVX2 static inline __m256 exp256_ps(__m256 x) noexcept {
        const __m256 x_lo = _mm256_set1_ps(-87.33654475f), x_hi = _mm256_set1_ps(88.0f);
        const __m256 xc = _mm256_min_ps(x_hi, _mm256_max_ps(x_lo, x));
        const __m256 kf = _mm256_round_ps(_mm256_mul_ps(xc, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693359375f), xc);
        r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(-2.12194440e-4f), r);
        __m256 p = _mm256_set1_ps(1.3888889e-3f);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3333338e-3f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1666668e-2f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666667e-1f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000000e-1f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
        const __m256i exp_bits = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127)), 23);
        return _mm256_andnot_ps(_mm256_cmp_ps(x, x_lo, _CMP_LT_OQ), _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits)));
    }

    INK2V_AVX2 static inline float hsum8_ps(__m256 v) noexcept {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_movehdup_ps(s));
        return _mm_cvtss_f32(s);
    }

    INK2V_AVX2 static void attn_head_avx2(const float* qv, const float* k_base, const float* v_base,
                                          int S, int stride, int hd, float scale, float* sc, float* ov) noexcept {
        if (hd == 64) {
            const __m256 q0 = _mm256_loadu_ps(qv + 0),  q1 = _mm256_loadu_ps(qv + 8);
            const __m256 q2 = _mm256_loadu_ps(qv + 16), q3 = _mm256_loadu_ps(qv + 24);
            const __m256 q4 = _mm256_loadu_ps(qv + 32), q5 = _mm256_loadu_ps(qv + 40);
            const __m256 q6 = _mm256_loadu_ps(qv + 48), q7 = _mm256_loadu_ps(qv + 56);
            float mx = -INFINITY;
            for (int ki = 0; ki < S; ++ki) {
                const float* kv = k_base + static_cast<size_t>(ki) * stride;
                __m256 s0 = _mm256_mul_ps(q0, _mm256_loadu_ps(kv + 0));
                __m256 s1 = _mm256_mul_ps(q1, _mm256_loadu_ps(kv + 8));
                s0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kv + 16), s0);
                s1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(kv + 24), s1);
                s0 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(kv + 32), s0);
                s1 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(kv + 40), s1);
                s0 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(kv + 48), s0);
                s1 = _mm256_fmadd_ps(q7, _mm256_loadu_ps(kv + 56), s1);
                const float val = hsum8_ps(_mm256_add_ps(s0, s1)) * scale;
                sc[ki] = val;
                if (val > mx) mx = val;
            }
            const __m256 vmx = _mm256_set1_ps(mx);
            __m256 vsum = _mm256_setzero_ps();
            int ki = 0;
            for (; ki + 7 < S; ki += 8) {
                const __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(sc + ki), vmx));
                _mm256_storeu_ps(sc + ki, e);
                vsum = _mm256_add_ps(vsum, e);
            }
            float sum = hsum8_ps(vsum);
            for (; ki < S; ++ki) { const float e = std::exp(sc[ki] - mx); sc[ki] = e; sum += e; }
            const float inv = 1.0f / sum;
            __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps(), o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
            __m256 o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps(), o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps();
            for (int k2 = 0; k2 < S; ++k2) {
                const __m256 pr = _mm256_set1_ps(sc[k2] * inv);
                const float* vv = v_base + static_cast<size_t>(k2) * stride;
                o0 = _mm256_fmadd_ps(pr, _mm256_loadu_ps(vv + 0),  o0);
                o1 = _mm256_fmadd_ps(pr, _mm256_loadu_ps(vv + 8),  o1);
                o2 = _mm256_fmadd_ps(pr, _mm256_loadu_ps(vv + 16), o2);
                o3 = _mm256_fmadd_ps(pr, _mm256_loadu_ps(vv + 24), o3);
                o4 = _mm256_fmadd_ps(pr, _mm256_loadu_ps(vv + 32), o4);
                o5 = _mm256_fmadd_ps(pr, _mm256_loadu_ps(vv + 40), o5);
                o6 = _mm256_fmadd_ps(pr, _mm256_loadu_ps(vv + 48), o6);
                o7 = _mm256_fmadd_ps(pr, _mm256_loadu_ps(vv + 56), o7);
            }
            _mm256_storeu_ps(ov + 0,  o0); _mm256_storeu_ps(ov + 8,  o1);
            _mm256_storeu_ps(ov + 16, o2); _mm256_storeu_ps(ov + 24, o3);
            _mm256_storeu_ps(ov + 32, o4); _mm256_storeu_ps(ov + 40, o5);
            _mm256_storeu_ps(ov + 48, o6); _mm256_storeu_ps(ov + 56, o7);
            return;
        }
        float mx = -INFINITY;
        for (int ki = 0; ki < S; ++ki) {
            const float* kv = k_base + static_cast<size_t>(ki) * stride;
            __m256 acc = _mm256_setzero_ps();
            int j = 0;
            for (; j + 7 < hd; j += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(qv + j), _mm256_loadu_ps(kv + j), acc);
            float dot = hsum8_ps(acc);
            for (; j < hd; ++j) dot += qv[j] * kv[j];
            sc[ki] = dot * scale;
            if (sc[ki] > mx) mx = sc[ki];
        }
        const __m256 vmx = _mm256_set1_ps(mx);
        __m256 vsum = _mm256_setzero_ps();
        int ki = 0;
        for (; ki + 7 < S; ki += 8) {
            const __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(sc + ki), vmx));
            _mm256_storeu_ps(sc + ki, e);
            vsum = _mm256_add_ps(vsum, e);
        }
        float sum = hsum8_ps(vsum);
        for (; ki < S; ++ki) { const float e = std::exp(sc[ki] - mx); sc[ki] = e; sum += e; }
        const float inv = 1.0f / sum;
        std::memset(ov, 0, static_cast<size_t>(hd) * sizeof(float));
        for (int k2 = 0; k2 < S; ++k2) {
            const float prob = sc[k2] * inv;
            const __m256 vp = _mm256_set1_ps(prob);
            const float* vv = v_base + static_cast<size_t>(k2) * stride;
            int j = 0;
            for (; j + 7 < hd; j += 8) _mm256_storeu_ps(ov + j, _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + j), _mm256_loadu_ps(ov + j)));
            for (; j < hd; ++j) ov[j] += prob * vv[j];
        }
    }

    INK2V_AVX2 static void layernorm_row_avx2(float* xr, const float* w, const float* b, int D, float eps) noexcept {
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        int d = 0;
        for (; d + 15 < D; d += 16) {
            s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xr + d));
            s1 = _mm256_add_ps(s1, _mm256_loadu_ps(xr + d + 8));
        }
        float mean = hsum8_ps(_mm256_add_ps(s0, s1));
        for (; d < D; ++d) mean += xr[d];
        mean /= static_cast<float>(D);
        const __m256 vmean = _mm256_set1_ps(mean);
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
        d = 0;
        for (; d + 15 < D; d += 16) {
            const __m256 t0 = _mm256_sub_ps(_mm256_loadu_ps(xr + d), vmean);
            const __m256 t1 = _mm256_sub_ps(_mm256_loadu_ps(xr + d + 8), vmean);
            v0 = _mm256_fmadd_ps(t0, t0, v0);
            v1 = _mm256_fmadd_ps(t1, t1, v1);
        }
        float var = hsum8_ps(_mm256_add_ps(v0, v1));
        for (; d < D; ++d) { const float t = xr[d] - mean; var += t * t; }
        const float inv = 1.0f / std::sqrt(var / static_cast<float>(D) + eps);
        const __m256 vinv = _mm256_set1_ps(inv);
        d = 0;
        for (; d + 7 < D; d += 8) {
            const __m256 u = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + d), vmean), vinv);
            _mm256_storeu_ps(xr + d, _mm256_fmadd_ps(u, _mm256_loadu_ps(w + d), _mm256_loadu_ps(b + d)));
        }
        for (; d < D; ++d) xr[d] = (xr[d] - mean) * inv * w[d] + b[d];
    }

    INK2V_AVX2 static inline void transpose_8x8_ps(__m256 r[8]) noexcept {
        const __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
        const __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
        const __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
        const __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
        const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
        r[0] = _mm256_permute2f128_ps(s0, s4, 0x20); r[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
        r[2] = _mm256_permute2f128_ps(s2, s6, 0x20); r[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
        r[4] = _mm256_permute2f128_ps(s0, s4, 0x31); r[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
        r[6] = _mm256_permute2f128_ps(s2, s6, 0x31); r[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
    }

    // Pack [nc, kc] slice of row-major W[N, K] into K-major panel[kc, 16] (zero-padded beyond nc).
    INK2V_AVX2 static void pack_panel_f32_avx2(const float* w, int n0, int nc, int k0, int kc, int K, float* dst) noexcept {
        const __m256 zero = _mm256_setzero_ps();
        int k = 0;
        for (; k + 7 < kc; k += 8) {
            __m256 lo[8];
            for (int r = 0; r < 8; ++r)
                lo[r] = (r < nc) ? _mm256_loadu_ps(w + static_cast<size_t>(n0 + r) * K + k0 + k) : zero;
            transpose_8x8_ps(lo);
            for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + t) * 16, lo[t]);
            if (nc > 8) {
                __m256 hi[8];
                for (int r = 0; r < 8; ++r)
                    hi[r] = (8 + r < nc) ? _mm256_loadu_ps(w + static_cast<size_t>(n0 + 8 + r) * K + k0 + k) : zero;
                transpose_8x8_ps(hi);
                for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + t) * 16 + 8, hi[t]);
            } else {
                for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + t) * 16 + 8, zero);
            }
        }
        for (; k < kc; ++k) {
            float* dk = dst + static_cast<size_t>(k) * 16;
            for (int r = 0; r < nc; ++r) dk[r] = w[static_cast<size_t>(n0 + r) * K + k0 + k];
            for (int r = nc; r < 16; ++r) dk[r] = 0.0f;
        }
    }

    template <int MR>
    INK2V_AVX2 static inline void micro_6x16_avx2(const float* A, int lda, const float* panel, int kc,
                                                  float* C, int ldc, int nc, const float* bias, bool first_k) noexcept {
        __m256 c0[MR], c1[MR];
        if (first_k) {
            __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
            if (bias) {
                if (nc == 16) {
                    b0 = _mm256_loadu_ps(bias);
                    b1 = _mm256_loadu_ps(bias + 8);
                } else {
                    alignas(32) float bt[16] = {};
                    for (int j = 0; j < nc; ++j) bt[j] = bias[j];
                    b0 = _mm256_load_ps(bt);
                    b1 = _mm256_load_ps(bt + 8);
                }
            }
            for (int r = 0; r < MR; ++r) { c0[r] = b0; c1[r] = b1; }
        } else if (nc == 16) {
            for (int r = 0; r < MR; ++r) {
                c0[r] = _mm256_loadu_ps(C + static_cast<size_t>(r) * ldc);
                c1[r] = _mm256_loadu_ps(C + static_cast<size_t>(r) * ldc + 8);
            }
        } else {
            for (int r = 0; r < MR; ++r) {
                alignas(32) float ct[16] = {};
                for (int j = 0; j < nc; ++j) ct[j] = C[static_cast<size_t>(r) * ldc + j];
                c0[r] = _mm256_load_ps(ct);
                c1[r] = _mm256_load_ps(ct + 8);
            }
        }
        for (int k = 0; k < kc; ++k) {
            const __m256 p0 = _mm256_loadu_ps(panel + static_cast<size_t>(k) * 16);
            const __m256 p1 = _mm256_loadu_ps(panel + static_cast<size_t>(k) * 16 + 8);
            for (int r = 0; r < MR; ++r) {
                const __m256 a = _mm256_broadcast_ss(A + static_cast<size_t>(r) * lda + k);
                c0[r] = _mm256_fmadd_ps(a, p0, c0[r]);
                c1[r] = _mm256_fmadd_ps(a, p1, c1[r]);
            }
        }
        if (nc == 16) {
            for (int r = 0; r < MR; ++r) {
                _mm256_storeu_ps(C + static_cast<size_t>(r) * ldc, c0[r]);
                _mm256_storeu_ps(C + static_cast<size_t>(r) * ldc + 8, c1[r]);
            }
        } else {
            for (int r = 0; r < MR; ++r) {
                alignas(32) float ct[16];
                _mm256_store_ps(ct, c0[r]);
                _mm256_store_ps(ct + 8, c1[r]);
                for (int j = 0; j < nc; ++j) C[static_cast<size_t>(r) * ldc + j] = ct[j];
            }
        }
    }

    INK2V_AVX2 static void linear_bias_avx2_tile(const float* x, const float* w, const float* b, float* y,
                                                 int M, int N, int K, int n0) noexcept {
        constexpr int KC = 256;
        const int nc = (std::min)(16, N - n0);
        alignas(32) float panel[KC * 16];
        const float* bn = b ? (b + n0) : nullptr;
        for (int k0 = 0; k0 < K; k0 += KC) {
            const int kc = (std::min)(KC, K - k0);
            const bool first_k = (k0 == 0);
            pack_panel_f32_avx2(w, n0, nc, k0, kc, K, panel);
            int m = 0;
            for (; m + 6 <= M; m += 6)
                micro_6x16_avx2<6>(x + static_cast<size_t>(m) * K + k0, K, panel, kc, y + static_cast<size_t>(m) * N + n0, N, nc, bn, first_k);
            switch (M - m) {
                case 5: micro_6x16_avx2<5>(x + static_cast<size_t>(m) * K + k0, K, panel, kc, y + static_cast<size_t>(m) * N + n0, N, nc, bn, first_k); break;
                case 4: micro_6x16_avx2<4>(x + static_cast<size_t>(m) * K + k0, K, panel, kc, y + static_cast<size_t>(m) * N + n0, N, nc, bn, first_k); break;
                case 3: micro_6x16_avx2<3>(x + static_cast<size_t>(m) * K + k0, K, panel, kc, y + static_cast<size_t>(m) * N + n0, N, nc, bn, first_k); break;
                case 2: micro_6x16_avx2<2>(x + static_cast<size_t>(m) * K + k0, K, panel, kc, y + static_cast<size_t>(m) * N + n0, N, nc, bn, first_k); break;
                case 1: micro_6x16_avx2<1>(x + static_cast<size_t>(m) * K + k0, K, panel, kc, y + static_cast<size_t>(m) * N + n0, N, nc, bn, first_k); break;
                default: break;
            }
        }
    }
#endif

    static void layer_norm_rows(float* x, const float* w, const float* b, int rows, int D, float eps) {
        const int n_thr = cpu_vision_threads(); (void)n_thr;
        const bool use_avx2 = cpu_has_avx2_fma();
        #pragma omp parallel for schedule(static) num_threads(n_thr)
        for (int r = 0; r < rows; ++r) {
            float* xr = x + static_cast<size_t>(r) * D;
#ifdef INK2V_HAVE_AVX2
            if (use_avx2) { layernorm_row_avx2(xr, w, b, D, eps); continue; }
#else
            (void)use_avx2;
#endif
            float mean = 0.0f;
            for (int d = 0; d < D; ++d) mean += xr[d];
            mean /= static_cast<float>(D);
            float var = 0.0f;
            for (int d = 0; d < D; ++d) { float t = xr[d] - mean; var += t * t; }
            const float inv = 1.0f / std::sqrt(var / static_cast<float>(D) + eps);
            for (int d = 0; d < D; ++d) xr[d] = (xr[d] - mean) * inv * w[d] + b[d];
        }
    }

    static void linear_bias(const float* x, const float* w, const float* b, float* y, int M, int N, int K) {
        const int n_thr = cpu_vision_threads(); (void)n_thr;
#ifdef INK2V_HAVE_AVX2
        if (cpu_has_avx2_fma()) {
            const int n_tiles = (N + 15) / 16;
            #pragma omp parallel for schedule(static) num_threads(n_thr)
            for (int t = 0; t < n_tiles; ++t) linear_bias_avx2_tile(x, w, b, y, M, N, K, t * 16);
            return;
        }
#endif
        #pragma omp parallel for schedule(static) num_threads(n_thr)
        for (int m = 0; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * K;
            float* ym = y + static_cast<size_t>(m) * N;
            for (int n = 0; n < N; ++n) {
                const float* wn = w + static_cast<size_t>(n) * K;
                float s = b ? b[n] : 0.0f;
                for (int k = 0; k < K; ++k) s += xm[k] * wn[k];
                ym[n] = s;
            }
        }
    }
};

}  // namespace ink2
