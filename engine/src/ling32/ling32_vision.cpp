// src/ling32/ling32_vision.cpp - see ling32_vision.hpp.  Host code only: weights, picture preparation, the float32 CPU encoder, M-RoPE positions, prompt expansion.
#include "strata/ling32/ling32_vision.hpp"

#include "strata/artifact/strata_reader.hpp"
#include "strata/ling32/ling32_json.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <thread>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#include "../../third_party/stb/stb_image.h"

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(_MSC_VER))
#define L32V_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace strata::ling32 {

// ================================================================================================ weights
uint64_t VisionWeights::bytes() const {
    uint64_t n = 2 * (patch_w.size() + pos.size() + lp0_w.size() + lp2_w.size()) + 4 * (patch_b.size() + merger_w.size() + merger_b.size() + lp0_b.size() + lp2_b.size());
    for (const auto& b : blk)
        n += 2 * (b.qkv_w.size() + b.proj_w.size() + b.fc1_w.size() + b.fc2_w.size()) + 4 * (b.n1w.size() + b.n1b.size() + b.n2w.size() + b.n2b.size() + b.qkv_b.size() + b.proj_b.size() + b.fc1_b.size() + b.fc2_b.size());
    return n;
}

namespace {
struct TInfo {
    std::string fmt;
    std::vector<int64_t> shape;
    uint64_t off = 0, bytes = 0;
};
}  // namespace

bool VisionWeights::load(const std::string& path, std::string& err, bool header_only) {
    artifact::StrataFileReader rd;
    if (!rd.open(path, err)) return false;
    if (rd.header().profile != artifact::StrataProfile::VisionShard) { err = "not a Vision shard (header profile " + std::to_string(static_cast<int>(rd.header().profile)) + ")"; return false; }
    std::map<std::string, TInfo> T;
    bool qwen = false;   // Qwen4-35B-A3B-Vision.strata: manifest key shard_role vision_encoder, tensors keyed dtype / nbytes, ALL tensors BF16 (biases and norms too), data in section 3
    try {
        const json::JVal m = json::json_parse(rd.manifest_json());
        if (const json::JVal* role = m.get("shard_role")) qwen = role->str() == "vision_encoder";
        const json::JVal& vc = m.at("vision_config");
        c.depth = static_cast<int>(vc.at("depth").i());
        c.hidden = static_cast<int>(vc.at("hidden_size").i());
        c.heads = static_cast<int>(vc.at("num_heads").i());
        c.ffn = static_cast<int>(vc.at("intermediate_size").i());
        c.patch = static_cast<int>(vc.at("patch_size").i());
        c.merge = static_cast<int>(vc.at("spatial_merge_size").i());
        c.temporal = static_cast<int>(vc.at("temporal_patch_size").i());
        c.pos_side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(vc.at("num_position_embeddings").i()))));
        if (const json::JVal* v = m.get("image_token_id")) c.image_token = static_cast<int>(v->i());
        if (const json::JVal* v = m.get("vision_start_token_id")) c.start_token = static_cast<int>(v->i());
        if (const json::JVal* v = m.get("vision_end_token_id")) c.end_token = static_cast<int>(v->i());
        if (qwen) {   // the model processor's values (preprocessor_config of Qwen's vision models); token ids of the Qwen4 vocabulary
            c.qwen = true;
            c.image_token = 248056;
            c.start_token = 248053;
            c.end_token = 248054;
            for (int ch = 0; ch < 3; ++ch) { c.mean[ch] = 0.5f; c.stdv[ch] = 0.5f; }
            const int64_t tok_px = static_cast<int64_t>(c.patch) * c.merge * c.patch * c.merge;
            c.min_pixels = 8 * tok_px;          // the picture reader's token limits: 8 .. 1024 tokens (strata-vision's GPU default; --vision-max-pixels lowers the top)
            c.max_pixels = 1024 * tok_px;
        }
        const json::JVal& ts = m.at("tensors");
        for (size_t i = 0; i < ts.size(); ++i) {
            const json::JVal& t = ts[i];
            TInfo ti;
            ti.fmt = (t.get("format") ? t.at("format") : t.at("dtype")).str();
            for (size_t d = 0; d < t.at("shape").size(); ++d) ti.shape.push_back(t.at("shape")[d].i());
            ti.off = static_cast<uint64_t>(t.at("offset").i());
            ti.bytes = static_cast<uint64_t>((t.get("bytes") ? t.at("bytes") : t.at("nbytes")).i());
            T[t.at("name").str()] = ti;
        }
    } catch (const std::exception& e) { err = std::string("vision manifest: ") + e.what(); return false; }
    if (c.hidden % c.heads != 0 || c.merge != 2 || c.temporal != 2) { err = "vision config not supported"; return false; }
    {   // the language model's hidden width is the projector's output width
        const char* last = qwen ? "model.visual.merger.linear_fc2.bias" : "linear_proj.2.bias";
        auto it = T.find(last);
        if (it == T.end() || it->second.shape.size() != 1) { err = std::string("vision file lacks ") + last; return false; }
        c.out_dim = static_cast<int>(it->second.shape[0]);
        if (qwen) {
            auto f1 = T.find("model.visual.merger.linear_fc1.bias");
            if (f1 == T.end() || f1->second.shape.size() != 1) { err = "vision file lacks model.visual.merger.linear_fc1.bias"; return false; }
            c.mid_dim = static_cast<int>(f1->second.shape[0]);
        }
    }
    const uint64_t base = rd.header().sections[qwen ? 3 : 1].file_offset;
    auto need = [&](const std::string& n, const char* fmt, int64_t numel, const TInfo*& out) {
        auto it = T.find(n);
        if (it == T.end()) { err = "vision file lacks tensor " + n; return false; }
        int64_t ne = 1;
        for (int64_t d : it->second.shape) ne *= d;
        if (it->second.fmt != fmt || ne != numel) { err = "tensor " + n + ": expected " + fmt + " with " + std::to_string(numel) + " values, file has " + it->second.fmt + " " + std::to_string(ne); return false; }
        if (base + it->second.off + static_cast<uint64_t>(ne) * (it->second.fmt == "F32" ? 4u : 2u) > rd.file_size()) { err = "tensor " + n + " lies past the end of the file (truncated download?)"; return false; }
        out = &it->second;
        return true;
    };
    auto rd_bf16 = [&](const std::string& n, int64_t numel, std::vector<uint16_t>& v) {
        const TInfo* t = nullptr;
        if (!need(n, "BF16", numel, t)) return false;
        if (header_only) return true;
        v.resize(static_cast<size_t>(numel));
        return rd.read_at(base + t->off, v.data(), v.size() * 2, err);
    };
    auto rd_f32 = [&](const std::string& n, int64_t numel, std::vector<float>& v) {
        const TInfo* t = nullptr;
        if (qwen) {   // the Qwen4 file keeps biases and norms in BF16 too: widened here (exact)
            if (!need(n, "BF16", numel, t)) return false;
            if (header_only) return true;
            std::vector<uint16_t> raw(static_cast<size_t>(numel));
            if (!rd.read_at(base + t->off, raw.data(), raw.size() * 2, err)) return false;
            v.resize(static_cast<size_t>(numel));
            for (size_t i = 0; i < raw.size(); ++i) { const uint32_t u = static_cast<uint32_t>(raw[i]) << 16; std::memcpy(&v[i], &u, 4); }
            return true;
        }
        if (!need(n, "F32", numel, t)) return false;
        if (header_only) return true;
        v.resize(static_cast<size_t>(numel));
        return rd.read_at(base + t->off, v.data(), v.size() * 4, err);
    };
    const int64_t D = c.hidden, F = c.ffn, MD = c.merged_dim(), O = c.out_dim, MID = c.mid();
    const std::string lp0n = qwen ? "model.visual.merger.linear_fc1" : "linear_proj.0", lp2n = qwen ? "model.visual.merger.linear_fc2" : "linear_proj.2";
    bool ok = rd_bf16("model.visual.patch_embed.proj.weight", D * c.patch_vals(), patch_w) && rd_f32("model.visual.patch_embed.proj.bias", D, patch_b) &&
              rd_bf16("model.visual.pos_embed.weight", static_cast<int64_t>(c.pos_side) * c.pos_side * D, pos) && rd_f32("model.visual.merger.norm.weight", D, merger_w) &&
              rd_f32("model.visual.merger.norm.bias", D, merger_b) && rd_bf16(lp0n + ".weight", MID * MD, lp0_w) && rd_f32(lp0n + ".bias", MID, lp0_b) &&
              rd_bf16(lp2n + ".weight", O * MID, lp2_w) && rd_f32(lp2n + ".bias", O, lp2_b);
    blk.assign(static_cast<size_t>(c.depth), VisionBlock{});
    for (int i = 0; ok && i < c.depth; ++i) {
        const std::string p = "model.visual.blocks." + std::to_string(i) + ".";
        VisionBlock& b = blk[static_cast<size_t>(i)];
        ok = rd_f32(p + "norm1.weight", D, b.n1w) && rd_f32(p + "norm1.bias", D, b.n1b) && rd_f32(p + "norm2.weight", D, b.n2w) && rd_f32(p + "norm2.bias", D, b.n2b) &&
             rd_bf16(p + "attn.qkv.weight", 3 * D * D, b.qkv_w) && rd_f32(p + "attn.qkv.bias", 3 * D, b.qkv_b) && rd_bf16(p + "attn.proj.weight", D * D, b.proj_w) &&
             rd_f32(p + "attn.proj.bias", D, b.proj_b) && rd_bf16(p + "mlp.linear_fc1.weight", F * D, b.fc1_w) && rd_f32(p + "mlp.linear_fc1.bias", F, b.fc1_b) &&
             rd_bf16(p + "mlp.linear_fc2.weight", D * F, b.fc2_w) && rd_f32(p + "mlp.linear_fc2.bias", D, b.fc2_b);
    }
    return ok;
}

// ================================================================================================ picture preparation
bool vision_smart_resize(int h, int w, int factor, int64_t min_px, int64_t max_px, int& oh, int& ow, bool reader_rule) {
    if (h < 1 || w < 1 || std::max(h, w) / static_cast<double>(std::min(h, w)) > 200.0) return false;
    if (reader_rule) {   // tools/vision/own/image_resize.cpp smart_resize, the same float32 expressions
        const float wf = static_cast<float>(w), hf = static_cast<float>(h), af = static_cast<float>(factor);
        int w_bar = std::max(factor, static_cast<int>(std::round(wf / af)) * factor);
        int h_bar = std::max(factor, static_cast<int>(std::round(hf / af)) * factor);
        const int64_t area = static_cast<int64_t>(h_bar) * w_bar;
        if (max_px > 0 && area > max_px) {
            const float beta = std::sqrt((hf * wf) / static_cast<float>(max_px));
            h_bar = std::max(factor, static_cast<int>(std::floor(hf / beta / af)) * factor);
            w_bar = std::max(factor, static_cast<int>(std::floor(wf / beta / af)) * factor);
        } else if (min_px > 0 && area < min_px) {
            const float beta = std::sqrt(static_cast<float>(min_px) / (hf * wf));
            h_bar = static_cast<int>(std::ceil(hf * beta / af)) * factor;
            w_bar = static_cast<int>(std::ceil(wf * beta / af)) * factor;
        }
        oh = h_bar;
        ow = w_bar;
        return true;
    }
    auto rnd = [](double v) { return static_cast<int>(std::nearbyint(v)); };   // Python round(): half to even
    int hb = rnd(h / static_cast<double>(factor)) * factor, wb = rnd(w / static_cast<double>(factor)) * factor;
    if (static_cast<int64_t>(hb) * wb > max_px) {
        const double beta = std::sqrt(static_cast<double>(h) * w / static_cast<double>(max_px));
        hb = std::max(factor, static_cast<int>(std::floor(h / beta / factor)) * factor);
        wb = std::max(factor, static_cast<int>(std::floor(w / beta / factor)) * factor);
    } else if (static_cast<int64_t>(hb) * wb < min_px) {
        const double beta = std::sqrt(static_cast<double>(min_px) / (static_cast<double>(h) * w));
        hb = static_cast<int>(std::ceil(h * beta / factor)) * factor;
        wb = static_cast<int>(std::ceil(w * beta / factor)) * factor;
    }
    oh = hb;
    ow = wb;
    return true;
}

namespace {
// Pillow's resampling (Resample.c, documented behaviour): per axis, support = 2 * max(1, scale) for the bicubic kernel (a = -0.5), taps normalised to sum 1, then converted to
// 22-bit fixed point; the sum starts at half an LSB and the result is clipped to 8 bits.  Horizontal pass first, then vertical, a pass is skipped when its size does not change.
double bicubic(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}
struct Taps {
    int ksize = 0;
    std::vector<int> bounds;   // [out][2] = first input index, tap count
    std::vector<int32_t> kk;   // [out][ksize]
};
Taps make_taps(int in_size, int out_size) {
    Taps t;
    const double scale = static_cast<double>(in_size) / out_size, fs = scale < 1.0 ? 1.0 : scale, support = 2.0 * fs;
    t.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    t.bounds.assign(static_cast<size_t>(out_size) * 2, 0);
    t.kk.assign(static_cast<size_t>(out_size) * t.ksize, 0);
    std::vector<double> k(static_cast<size_t>(t.ksize));
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale, ss = 1.0 / fs;
        int xmin = static_cast<int>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double ww = 0;
        std::fill(k.begin(), k.end(), 0.0);
        for (int x = 0; x < xmax; ++x) {
            const double w = bicubic((x + xmin - center + 0.5) * ss);
            k[static_cast<size_t>(x)] = w;
            ww += w;
        }
        if (ww != 0.0)
            for (int x = 0; x < xmax; ++x) k[static_cast<size_t>(x)] /= ww;
        for (int x = 0; x < t.ksize; ++x) {
            const double v = k[static_cast<size_t>(x)];
            t.kk[static_cast<size_t>(xx) * t.ksize + x] = static_cast<int32_t>(v < 0 ? -0.5 + v * (1 << 22) : 0.5 + v * (1 << 22));
        }
        t.bounds[static_cast<size_t>(xx) * 2] = xmin;
        t.bounds[static_cast<size_t>(xx) * 2 + 1] = xmax;
    }
    return t;
}
inline uint8_t clip8(int64_t v) {
    v >>= 22;
    return static_cast<uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v);
}
}  // namespace

void vision_pil_resize_rgb(const uint8_t* src, int sw, int sh, std::vector<uint8_t>& dst, int dw, int dh) {
    std::vector<uint8_t> mid;
    const uint8_t* cur = src;
    int cw = sw;
    if (dw != sw) {
        const Taps t = make_taps(sw, dw);
        mid.assign(static_cast<size_t>(dw) * sh * 3, 0);
        for (int y = 0; y < sh; ++y)
            for (int x = 0; x < dw; ++x) {
                const int xmin = t.bounds[static_cast<size_t>(x) * 2], n = t.bounds[static_cast<size_t>(x) * 2 + 1];
                const int32_t* k = &t.kk[static_cast<size_t>(x) * t.ksize];
                for (int ch = 0; ch < 3; ++ch) {
                    int64_t s = 1 << 21;
                    for (int i = 0; i < n; ++i) s += static_cast<int64_t>(src[(static_cast<size_t>(y) * sw + xmin + i) * 3 + ch]) * k[i];
                    mid[(static_cast<size_t>(y) * dw + x) * 3 + ch] = clip8(s);
                }
            }
        cur = mid.data();
        cw = dw;
    }
    if (dh != sh) {
        const Taps t = make_taps(sh, dh);
        dst.assign(static_cast<size_t>(cw) * dh * 3, 0);
        for (int y = 0; y < dh; ++y) {
            const int ymin = t.bounds[static_cast<size_t>(y) * 2], n = t.bounds[static_cast<size_t>(y) * 2 + 1];
            const int32_t* k = &t.kk[static_cast<size_t>(y) * t.ksize];
            for (int x = 0; x < cw; ++x)
                for (int ch = 0; ch < 3; ++ch) {
                    int64_t s = 1 << 21;
                    for (int i = 0; i < n; ++i) s += static_cast<int64_t>(cur[(static_cast<size_t>(ymin + i) * cw + x) * 3 + ch]) * k[i];
                    dst[(static_cast<size_t>(y) * cw + x) * 3 + ch] = clip8(s);
                }
        }
    } else {
        dst.assign(cur, cur + static_cast<size_t>(cw) * sh * 3);
    }
}

bool vision_prepare_rgb(const VisionCfg& c, const uint8_t* rgb, int w, int h, PreparedImage& out, std::string& err) {
    int oh = 0, ow = 0;
    if (!vision_smart_resize(h, w, c.patch * c.merge, c.min_pixels, c.max_pixels, oh, ow, c.qwen)) { err = "picture " + std::to_string(w) + "x" + std::to_string(h) + ": aspect ratio above 200"; return false; }
    if (c.qwen) {   // the reader's resize_pad_ceil (tools/vision/own/image_resize.cpp): fit inside the target keeping the aspect ratio, centre, black borders (the GGUF build and the Mac pad, they do not stretch)
        const double r = std::min(static_cast<double>(ow) / static_cast<double>(w), static_cast<double>(oh) / static_cast<double>(h));
        const int nw = std::min(ow, static_cast<int>(std::ceil(static_cast<double>(w) * r))), nh = std::min(oh, static_cast<int>(std::ceil(static_cast<double>(h) * r)));
        std::vector<uint8_t> fit;
        vision_pil_resize_rgb(rgb, w, h, fit, nw, nh);
        if (nw == ow && nh == oh) {
            out.rgb = std::move(fit);
        } else {
            out.rgb.assign(static_cast<size_t>(ow) * oh * 3, 0);
            const int left = (ow - nw) / 2, top = (oh - nh) / 2;
            for (int y = 0; y < nh; ++y) std::memcpy(&out.rgb[(static_cast<size_t>(y + top) * ow + left) * 3], &fit[static_cast<size_t>(y) * nw * 3], static_cast<size_t>(nw) * 3);
        }
    } else {
        vision_pil_resize_rgb(rgb, w, h, out.rgb, ow, oh);
    }
    out.h = oh;
    out.w = ow;
    out.gh = oh / c.patch;
    out.gw = ow / c.patch;
    const int P = c.patch, M = c.merge, gh = out.gh, gw = out.gw, PV = c.patch_vals();
    out.pix.assign(static_cast<size_t>(gh) * gw * PV, 0.0f);
    // rescale (a double multiply by 1/255 rounded to float32) and normalise in float32, like the processor; the temporal axis holds the same frame twice
    float lut[3][256];
    for (int ch = 0; ch < 3; ++ch)
        for (int v = 0; v < 256; ++v) {
            const float a = c.qwen ? static_cast<float>(v) / 255.0f : static_cast<float>(static_cast<double>(v) * (1.0 / 255.0));   // (Qwen: the reader's own float32 expression)
            lut[ch][v] = (a - c.mean[ch]) / c.stdv[ch];
        }
    for (int br = 0; br < gh / M; ++br)
        for (int bc = 0; bc < gw / M; ++bc)
            for (int dy = 0; dy < M; ++dy)
                for (int dx = 0; dx < M; ++dx) {
                    const size_t patch = ((static_cast<size_t>(br) * (gw / M) + bc) * M + dy) * M + dx;
                    float* dst = &out.pix[patch * PV];
                    for (int ch = 0; ch < 3; ++ch)
                        for (int py = 0; py < P; ++py)
                            for (int px = 0; px < P; ++px) {
                                const int y = (br * M + dy) * P + py, x = (bc * M + dx) * P + px;
                                const float v = lut[ch][out.rgb[(static_cast<size_t>(y) * ow + x) * 3 + ch]];
                                for (int t = 0; t < c.temporal; ++t) dst[(static_cast<size_t>(ch) * c.temporal + t) * P * P + py * P + px] = v;
                            }
                }
    return true;
}

bool vision_prepare_file(const VisionCfg& c, const std::string& path, PreparedImage& out, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot read " + path; return false; }
    std::vector<uint8_t> buf;
    std::vector<uint8_t> tmp(65536);
    size_t n;
    while ((n = std::fread(tmp.data(), 1, tmp.size(), f)) > 0) buf.insert(buf.end(), tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(n));
    std::fclose(f);
    int w = 0, h = 0, comp = 0;
    uint8_t* px = stbi_load_from_memory(buf.data(), static_cast<int>(buf.size()), &w, &h, &comp, 3);
    if (!px) { err = "cannot decode " + path + ": " + stbi_failure_reason(); return false; }
    const bool ok = vision_prepare_rgb(c, px, w, h, out, err);
    stbi_image_free(px);
    return ok;
}

// ================================================================================================ the CPU encoder
namespace {

bool cpu_has_avx2_fma() {
#ifdef L32V_X86
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)   // clang for Windows (the ROCm one) has no __cpu_model: use cpuid below
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
#else
    int r[4];
    __cpuidex(r, 7, 0);
    const bool avx2 = (r[1] & (1 << 5)) != 0;
    __cpuid(r, 1);
    const bool fma = (r[2] & (1 << 12)) != 0, osxsave = (r[2] & (1 << 27)) != 0;
#if defined(__clang__)
    unsigned xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));   // clang-cl style: _xgetbv needs the xsave target feature
    (void)xhi;
    return avx2 && fma && osxsave && ((xlo & 6) == 6);
#else
    return avx2 && fma && osxsave && ((_xgetbv(0) & 6) == 6);
#endif
#endif
#else
    return false;
#endif
}

inline float bf16f(uint16_t v) {
    const uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Scoped persistent worker pool created once per vision_encode_cpu() call (zero global threads retained,
// eliminates ~280 OS thread spawn/join cycles per image).
struct VisionPool {
    explicit VisionPool(int nthreads) : nth_(std::max(1, nthreads)) {
        for (int t = 1; t < nth_; ++t) th_.emplace_back([this, t] { worker(t); });
    }
    ~VisionPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    template <class F>
    void run(int n, F&& fn) {
        if (n <= 0) return;
        if (nth_ <= 1 || n <= 1) {
            for (int i = 0; i < n; ++i) fn(i, 0);
            return;
        }
        std::function<void(int, int)> cb = std::ref(fn);
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &cb;
            total_ = n;
            next_.store(0, std::memory_order_relaxed);
            busy_ = nth_ - 1;
            ++gen_;
        }
        cv_.notify_all();
        for (int i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < n;) cb(i, 0);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return busy_ == 0; });
    }

private:
    void worker(int id) {
        int seen = 0;
        for (;;) {
            const std::function<void(int, int)>* f = nullptr;
            int n = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
                f = fn_;
                n = total_;
            }
            for (int i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < n;) (*f)(i, id);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--busy_ == 0) cv_done_.notify_all();
            }
        }
    }
    int nth_ = 1;
    std::vector<std::thread> th_;
    std::mutex mu_;
    std::condition_variable cv_, cv_done_;
    const std::function<void(int, int)>* fn_ = nullptr;
    std::atomic<int> next_{0};
    int total_ = 0, gen_ = 0, busy_ = 0;
    bool stop_ = false;
};

// A weight operand W(n, k): [N, K] row-major (kn = false: W(n, k) = p[n * ld + k]) or [K, N] (kn = true: W(n, k) = p[k * ld + n]), float32 or BF16.
struct WSrc {
    const void* p = nullptr;
    bool bf16 = false, kn = false;
    int64_t ld = 0;
};

constexpr int kNR = 16, kMR = 6, kKC = 512;

#ifdef L32V_X86
#if defined(__GNUC__) || defined(__clang__)
#define L32V_AVX2 __attribute__((target("avx2,fma")))
#else
#define L32V_AVX2
#endif

L32V_AVX2 inline __m256 ld_bf16_8(const uint16_t* p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
}

L32V_AVX2 inline void transpose_8x8_ps(__m256 r0, __m256 r1, __m256 r2, __m256 r3,
                                       __m256 r4, __m256 r5, __m256 r6, __m256 r7, float* dst) {
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    _mm256_storeu_ps(dst + 0 * kNR, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst + 1 * kNR, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst + 2 * kNR, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst + 3 * kNR, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst + 4 * kNR, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst + 5 * kNR, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst + 6 * kNR, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst + 7 * kNR, _mm256_permute2f128_ps(s3, s7, 0x31));
}

L32V_AVX2 void pack_panel_avx2(const WSrc& W, int n0, int nc, int K, float* panel) {
    if (nc < kNR) std::memset(panel, 0, sizeof(float) * static_cast<size_t>(K) * kNR);
    if (!W.kn) {
        const int k8 = K & ~7;
        for (int j0 = 0; j0 + 8 <= nc; j0 += 8) {
            if (W.bf16) {
                const uint16_t* r[8];
                for (int i = 0; i < 8; ++i) r[i] = static_cast<const uint16_t*>(W.p) + static_cast<size_t>(n0 + j0 + i) * W.ld;
                for (int k = 0; k < k8; k += 8)
                    transpose_8x8_ps(ld_bf16_8(r[0] + k), ld_bf16_8(r[1] + k), ld_bf16_8(r[2] + k), ld_bf16_8(r[3] + k),
                                     ld_bf16_8(r[4] + k), ld_bf16_8(r[5] + k), ld_bf16_8(r[6] + k), ld_bf16_8(r[7] + k),
                                     panel + static_cast<size_t>(k) * kNR + j0);
                for (int k = k8; k < K; ++k)
                    for (int i = 0; i < 8; ++i) panel[static_cast<size_t>(k) * kNR + j0 + i] = bf16f(r[i][k]);
            } else {
                const float* r[8];
                for (int i = 0; i < 8; ++i) r[i] = static_cast<const float*>(W.p) + static_cast<size_t>(n0 + j0 + i) * W.ld;
                for (int k = 0; k < k8; k += 8)
                    transpose_8x8_ps(_mm256_loadu_ps(r[0] + k), _mm256_loadu_ps(r[1] + k), _mm256_loadu_ps(r[2] + k), _mm256_loadu_ps(r[3] + k),
                                     _mm256_loadu_ps(r[4] + k), _mm256_loadu_ps(r[5] + k), _mm256_loadu_ps(r[6] + k), _mm256_loadu_ps(r[7] + k),
                                     panel + static_cast<size_t>(k) * kNR + j0);
                for (int k = k8; k < K; ++k)
                    for (int i = 0; i < 8; ++i) panel[static_cast<size_t>(k) * kNR + j0 + i] = r[i][k];
            }
        }
        for (int j = nc & ~7; j < nc; ++j) {
            if (W.bf16) {
                const uint16_t* row = static_cast<const uint16_t*>(W.p) + static_cast<size_t>(n0 + j) * W.ld;
                for (int k = 0; k < K; ++k) panel[static_cast<size_t>(k) * kNR + j] = bf16f(row[k]);
            } else {
                const float* row = static_cast<const float*>(W.p) + static_cast<size_t>(n0 + j) * W.ld;
                for (int k = 0; k < K; ++k) panel[static_cast<size_t>(k) * kNR + j] = row[k];
            }
        }
    } else {
        for (int k = 0; k < K; ++k) {
            float* d = panel + static_cast<size_t>(k) * kNR;
            if (W.bf16) {
                const uint16_t* row = static_cast<const uint16_t*>(W.p) + static_cast<size_t>(k) * W.ld + n0;
                int j = 0;
                for (; j + 7 < nc; j += 8) _mm256_storeu_ps(d + j, ld_bf16_8(row + j));
                for (; j < nc; ++j) d[j] = bf16f(row[j]);
            } else {
                const float* row = static_cast<const float*>(W.p) + static_cast<size_t>(k) * W.ld + n0;
                int j = 0;
                for (; j + 7 < nc; j += 8) _mm256_storeu_ps(d + j, _mm256_loadu_ps(row + j));
                for (; j < nc; ++j) d[j] = row[j];
            }
        }
    }
}

// Operand order (x second) preserves NaN through x86 vmaxps/vminps.
L32V_AVX2 inline __m256 exp256_ps(__m256 x) {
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

L32V_AVX2 void softmax_row_avx2(float* s, int S, float scale, float& inv_out) {
    __m256 vmx = _mm256_set1_ps(-INFINITY);
    int j = 0;
    for (; j + 7 < S; j += 8) vmx = _mm256_max_ps(vmx, _mm256_loadu_ps(s + j));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmx), _mm256_extractf128_ps(vmx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    float mx = _mm_cvtss_f32(m4);
    for (; j < S; ++j) mx = std::max(mx, s[j]);
    const __m256 vmx_b = _mm256_set1_ps(mx), vsc = _mm256_set1_ps(scale);
    __m256 vsum = _mm256_setzero_ps();
    j = 0;
    for (; j + 7 < S; j += 8) {
        const __m256 e = exp256_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(s + j), vmx_b), vsc));
        _mm256_storeu_ps(s + j, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    __m128 h4 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    h4 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
    h4 = _mm_add_ss(h4, _mm_shuffle_ps(h4, h4, 1));
    float sum = _mm_cvtss_f32(h4);
    for (; j < S; ++j) { s[j] = std::exp((s[j] - mx) * scale); sum += s[j]; }
    inv_out = 1.0f / sum;
}

L32V_AVX2 void gelu_tanh_slice_avx2(float* p, size_t a, size_t b) {
    const __m256 c0 = _mm256_set1_ps(0.7978845608028654f), c1 = _mm256_set1_ps(0.044715f);
    const __m256 half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.0f), two = _mm256_set1_ps(2.0f);
    const __m256 neg2 = _mm256_set1_ps(-2.0f), sign_mask = _mm256_set1_ps(-0.0f);
    size_t i = a;
    for (; i + 7 < b; i += 8) {
        const __m256 x = _mm256_loadu_ps(p + i);
        const __m256 z = _mm256_mul_ps(c0, _mm256_fmadd_ps(c1, _mm256_mul_ps(_mm256_mul_ps(x, x), x), x));
        const __m256 az = _mm256_andnot_ps(sign_mask, z);
        const __m256 em2 = exp256_ps(_mm256_mul_ps(neg2, az));
        const __m256 t_abs = _mm256_sub_ps(_mm256_div_ps(two, _mm256_add_ps(one, em2)), one);
        const __m256 th = _mm256_or_ps(t_abs, _mm256_and_ps(z, sign_mask));
        _mm256_storeu_ps(p + i, _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, th)));
    }
    for (; i < b; ++i) {
        const float x = p[i];
        p[i] = 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    }
}

L32V_AVX2 void layernorm_row_avx2(const float* xr, const float* w, const float* b, float* yr, int D, float eps) {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    int i = 0;
    for (; i + 7 < D; i += 8) {
        const __m256 v = _mm256_loadu_ps(xr + i);
        s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
        s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
    }
    s0 = _mm256_add_pd(s0, s1);
    __m128d sd = _mm_add_pd(_mm256_castpd256_pd128(s0), _mm256_extractf128_pd(s0, 1));
    double s = _mm_cvtsd_f64(_mm_add_sd(sd, _mm_unpackhi_pd(sd, sd)));
    for (; i < D; ++i) s += xr[i];
    const double mu = s / D;
    const __m256d vmu = _mm256_set1_pd(mu);
    __m256d v0 = _mm256_setzero_pd(), v1 = _mm256_setzero_pd();
    i = 0;
    for (; i + 7 < D; i += 8) {
        const __m256 v = _mm256_loadu_ps(xr + i);
        const __m256d d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), vmu);
        const __m256d d1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)), vmu);
        v0 = _mm256_fmadd_pd(d0, d0, v0);
        v1 = _mm256_fmadd_pd(d1, d1, v1);
    }
    v0 = _mm256_add_pd(v0, v1);
    __m128d vd = _mm_add_pd(_mm256_castpd256_pd128(v0), _mm256_extractf128_pd(v0, 1));
    double vsum = _mm_cvtsd_f64(_mm_add_sd(vd, _mm_unpackhi_pd(vd, vd)));
    for (; i < D; ++i) vsum += (xr[i] - mu) * (xr[i] - mu);
    const float inv = static_cast<float>(1.0 / std::sqrt(vsum / D + eps));
    const __m256 vmuf = _mm256_set1_ps(static_cast<float>(mu)), vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 7 < D; i += 8) {
        const __m256 d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + i), vmuf), vinv);
        _mm256_storeu_ps(yr + i, _mm256_fmadd_ps(d, _mm256_loadu_ps(w + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < D; ++i) yr[i] = static_cast<float>(xr[i] - mu) * inv * w[i] + b[i];
}
#endif

// panel[k * 16 + j] = W(n0 + j, k) for j < nc (zero beyond), k in [0, K)
void pack_panel(const WSrc& W, int n0, int nc, int K, float* panel) {
#ifdef L32V_X86
    if (cpu_has_avx2_fma()) { pack_panel_avx2(W, n0, nc, K, panel); return; }
#endif
    if (nc < kNR) std::memset(panel, 0, sizeof(float) * static_cast<size_t>(K) * kNR);
    if (!W.kn) {
        for (int j = 0; j < nc; ++j) {
            if (W.bf16) {
                const uint16_t* row = static_cast<const uint16_t*>(W.p) + static_cast<size_t>(n0 + j) * W.ld;
                for (int k = 0; k < K; ++k) panel[static_cast<size_t>(k) * kNR + j] = bf16f(row[k]);
            } else {
                const float* row = static_cast<const float*>(W.p) + static_cast<size_t>(n0 + j) * W.ld;
                for (int k = 0; k < K; ++k) panel[static_cast<size_t>(k) * kNR + j] = row[k];
            }
        }
    } else {
        for (int k = 0; k < K; ++k) {
            float* d = panel + static_cast<size_t>(k) * kNR;
            if (W.bf16) {
                const uint16_t* row = static_cast<const uint16_t*>(W.p) + static_cast<size_t>(k) * W.ld + n0;
                for (int j = 0; j < nc; ++j) d[j] = bf16f(row[j]);
            } else {
                const float* row = static_cast<const float*>(W.p) + static_cast<size_t>(k) * W.ld + n0;
                for (int j = 0; j < nc; ++j) d[j] = row[j];
            }
        }
    }
}

// C[mr x 16] (+)= A[mr x kc] * panel[kc x 16], accumulators in `acc` (mr x 16) which the caller initialises and stores
template <int MR>
inline void micro_scalar(const float* A, int64_t lda, const float* panel, int kc, float* acc) {
    for (int k = 0; k < kc; ++k)
        for (int r = 0; r < MR; ++r) {
            const float a = A[static_cast<size_t>(r) * lda + k];
            for (int j = 0; j < kNR; ++j) acc[r * kNR + j] += a * panel[static_cast<size_t>(k) * kNR + j];
        }
}

#ifdef L32V_X86
template <int MR>
L32V_AVX2 inline void micro_avx2(const float* A, int64_t lda, const float* panel, int kc, float* acc) {
    __m256 c[MR][2];
    for (int r = 0; r < MR; ++r) {
        c[r][0] = _mm256_loadu_ps(acc + r * kNR);
        c[r][1] = _mm256_loadu_ps(acc + r * kNR + 8);
    }
    for (int k = 0; k < kc; ++k) {
        const __m256 b0 = _mm256_loadu_ps(panel + static_cast<size_t>(k) * kNR), b1 = _mm256_loadu_ps(panel + static_cast<size_t>(k) * kNR + 8);
        for (int r = 0; r < MR; ++r) {
            const __m256 a = _mm256_broadcast_ss(A + static_cast<size_t>(r) * lda + k);
            c[r][0] = _mm256_fmadd_ps(a, b0, c[r][0]);
            c[r][1] = _mm256_fmadd_ps(a, b1, c[r][1]);
        }
    }
    for (int r = 0; r < MR; ++r) {
        _mm256_storeu_ps(acc + r * kNR, c[r][0]);
        _mm256_storeu_ps(acc + r * kNR + 8, c[r][1]);
    }
}
#endif

#if defined(__ARM_NEON) && defined(__aarch64__)
// Apple Silicon / ARM64: the same product with NEON fused multiply-adds, one fused step per element per k like the AVX2 kernel (so the sums are the same numbers)
template <int MR>
inline void micro_neon(const float* A, int64_t lda, const float* panel, int kc, float* acc) {
    float32x4_t c[MR][4];
    for (int r = 0; r < MR; ++r)
        for (int i = 0; i < 4; ++i) c[r][i] = vld1q_f32(acc + r * kNR + 4 * i);
    for (int k = 0; k < kc; ++k) {
        const float* pk = panel + static_cast<size_t>(k) * kNR;
        const float32x4_t b0 = vld1q_f32(pk), b1 = vld1q_f32(pk + 4), b2 = vld1q_f32(pk + 8), b3 = vld1q_f32(pk + 12);
        for (int r = 0; r < MR; ++r) {
            const float32x4_t a = vdupq_n_f32(A[static_cast<size_t>(r) * lda + k]);
            c[r][0] = vfmaq_f32(c[r][0], a, b0);
            c[r][1] = vfmaq_f32(c[r][1], a, b1);
            c[r][2] = vfmaq_f32(c[r][2], a, b2);
            c[r][3] = vfmaq_f32(c[r][3], a, b3);
        }
    }
    for (int r = 0; r < MR; ++r)
        for (int i = 0; i < 4; ++i) vst1q_f32(acc + r * kNR + 4 * i, c[r][i]);
}
#endif

template <int MR>
inline void micro(bool avx, const float* A, int64_t lda, const float* panel, int kc, float* acc) {
#ifdef L32V_X86
    if (avx) { micro_avx2<MR>(A, lda, panel, kc, acc); return; }
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
    (void)avx;
    micro_neon<MR>(A, lda, panel, kc, acc);
    return;
#endif
    (void)avx;
    micro_scalar<MR>(A, lda, panel, kc, acc);
}

void micro_dispatch(bool avx, int mr, const float* A, int64_t lda, const float* panel, int kc, float* acc) {
    switch (mr) {
        case 6: micro<6>(avx, A, lda, panel, kc, acc); break;
        case 5: micro<5>(avx, A, lda, panel, kc, acc); break;
        case 4: micro<4>(avx, A, lda, panel, kc, acc); break;
        case 3: micro<3>(avx, A, lda, panel, kc, acc); break;
        case 2: micro<2>(avx, A, lda, panel, kc, acc); break;
        default: micro<1>(avx, A, lda, panel, kc, acc); break;
    }
}

// C[m, n] = (add ? C[m, n] : 0) + bias[n] + sum_k A[m, k] * W(n, k).  Parallel over the 16-wide column panels.
void gemm_packed_single(bool avx, int M, int N, int K, const float* A, int64_t lda, const float* packed_panels, float* C, int64_t ldc) {
    const int np = (N + kNR - 1) / kNR;
    float acc[kMR * kNR];
    for (int pi = 0; pi < np; ++pi) {
        const int n0 = pi * kNR, nc = std::min(kNR, N - n0);
        const float* pn = packed_panels + static_cast<size_t>(pi) * static_cast<size_t>(K) * kNR;
        for (int k0 = 0; k0 < K; k0 += kKC) {
            const int kc = std::min(kKC, K - k0);
            for (int m0 = 0; m0 < M; m0 += kMR) {
                const int mr = std::min(kMR, M - m0);
                for (int r = 0; r < mr; ++r) {
                    float* crow = C + static_cast<size_t>(m0 + r) * ldc + n0;
                    for (int j = 0; j < kNR; ++j) acc[r * kNR + j] = (j < nc && k0 > 0) ? crow[j] : 0.0f;
                }
                micro_dispatch(avx, mr, A + static_cast<size_t>(m0) * lda + k0, lda, pn + static_cast<size_t>(k0) * kNR, kc, acc);
                for (int r = 0; r < mr; ++r) {
                    float* crow = C + static_cast<size_t>(m0 + r) * ldc + n0;
                    for (int j = 0; j < nc; ++j) crow[j] = acc[r * kNR + j];
                }
            }
        }
    }
}

void gemm(VisionPool& pool, int M, int N, int K, const float* A, int64_t lda, const WSrc& W, const float* bias,
          float* C, int64_t ldc, bool add, std::vector<float>& scratch) {
    if (add) {
        // C += A W^T + bias: the product is summed on its own (small numbers) and added to C once.  Summing the terms into C itself would round every partial sum at the scale of the residual
        // stream, whose few outlier channels are large: that cost the CPU encoder a factor 3 in accuracy against the GPU one.
        scratch.resize(static_cast<size_t>(M) * N);
        gemm(pool, M, N, K, A, lda, W, bias, scratch.data(), N, false, scratch);
        pool.run((M + 15) / 16, [&](int blk, int) {
            for (int r = blk * 16; r < std::min(M, blk * 16 + 16); ++r)
                for (int j = 0; j < N; ++j) C[static_cast<size_t>(r) * ldc + j] += scratch[static_cast<size_t>(r) * N + j];
        });
        return;
    }
    const bool avx = cpu_has_avx2_fma();
    const int np = (N + kNR - 1) / kNR;
    pool.run(np, [&](int pi, int) {
        thread_local std::vector<float> pn;
        pn.resize(static_cast<size_t>(K) * kNR);
        const int n0 = pi * kNR, nc = std::min(kNR, N - n0);
        pack_panel(W, n0, nc, K, pn.data());
        float acc[kMR * kNR];
        for (int k0 = 0; k0 < K; k0 += kKC) {
            const int kc = std::min(kKC, K - k0);
            for (int m0 = 0; m0 < M; m0 += kMR) {
                const int mr = std::min(kMR, M - m0);
                for (int r = 0; r < mr; ++r) {
                    float* crow = C + static_cast<size_t>(m0 + r) * ldc + n0;
                    for (int j = 0; j < kNR; ++j) {
                        float v = 0.0f;
                        if (j < nc) {
                            if (k0 == 0) v = bias ? bias[n0 + j] : 0.0f;
                            else v = crow[j];
                        }
                        acc[r * kNR + j] = v;
                    }
                }
                micro_dispatch(avx, mr, A + static_cast<size_t>(m0) * lda + k0, lda, pn.data() + static_cast<size_t>(k0) * kNR, kc, acc);
                for (int r = 0; r < mr; ++r) {
                    float* crow = C + static_cast<size_t>(m0 + r) * ldc + n0;
                    for (int j = 0; j < nc; ++j) crow[j] = acc[r * kNR + j];
                }
            }
        }
    });
}

void layer_norm_rows(VisionPool& pool, const float* x, const float* w, const float* b, float* y, int rows, int D, float eps) {
    const bool avx = cpu_has_avx2_fma();
    pool.run((rows + 31) / 32, [&](int blk, int) {
        for (int r = blk * 32; r < std::min(rows, blk * 32 + 32); ++r) {
            const float* xr = x + static_cast<size_t>(r) * D;
            float* yr = y + static_cast<size_t>(r) * D;
#ifdef L32V_X86
            if (avx) { layernorm_row_avx2(xr, w, b, yr, D, eps); continue; }
#endif
            (void)avx;
            double s = 0;
            for (int i = 0; i < D; ++i) s += xr[i];
            const double mu = s / D;
            double v = 0;
            for (int i = 0; i < D; ++i) v += (xr[i] - mu) * (xr[i] - mu);
            const float inv = static_cast<float>(1.0 / std::sqrt(v / D + eps));
            for (int i = 0; i < D; ++i) yr[i] = static_cast<float>(xr[i] - mu) * inv * w[i] + b[i];
        }
    });
}

inline float gelu_tanh_f(float x) { return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
inline float gelu_erf_f(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f)); }

}  // namespace

bool vision_encode_cpu(const VisionWeights& W, const PreparedImage& img, std::vector<float>& out, std::string& err, int threads, VisionCheckpoints* ck) {
    const VisionCfg& c = W.c;
    if (img.pix.empty() || img.gh % c.merge || img.gw % c.merge) { err = "vision: empty or misaligned picture"; return false; }
    if (threads <= 0) threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    VisionPool pool(threads);
    const bool avx = cpu_has_avx2_fma();
    const int S = img.gh * img.gw, D = c.hidden, H = c.heads, hd = c.head_dim(), F = c.ffn, PV = c.patch_vals();
    const int gh = img.gh, gw = img.gw, M2 = c.merge;
    std::vector<float> x(static_cast<size_t>(S) * D), h(static_cast<size_t>(S) * D), qkv(static_cast<size_t>(S) * 3 * D), att(static_cast<size_t>(S) * D), mlp(static_cast<size_t>(S) * F), scratch;
    // patch embed (conv3d as a linear layer over the flattened [C, T, P, P]) + the learned position grid, bilinearly resampled to (gh, gw)
    gemm(pool, S, D, PV, img.pix.data(), PV, WSrc{W.patch_w.data(), true, false, PV}, W.patch_b.data(), x.data(), D, false, scratch);
    {
        const int side = c.pos_side;
        auto lin = [&](int i, int n, double& idx, int& fl, int& ce, double& d) {
            idx = n > 1 ? i * (static_cast<double>(side - 1) / (n - 1)) : 0.0;
            fl = static_cast<int>(idx);
            ce = std::min(fl + 1, side - 1);
            d = idx - fl;
        };
        for (int br = 0; br < gh / M2; ++br)
            for (int bc = 0; bc < gw / M2; ++bc)
                for (int dy = 0; dy < M2; ++dy)
                    for (int dx = 0; dx < M2; ++dx) {
                        const int row = br * M2 + dy, col = bc * M2 + dx;
                        double hi, wi, dh, dw;
                        int hf, hc, wf, wc;
                        lin(row, gh, hi, hf, hc, dh);
                        lin(col, gw, wi, wf, wc, dw);
                        const float w11 = static_cast<float>(dh * dw), w10 = static_cast<float>(dh - dh * dw), w01 = static_cast<float>(dw - dh * dw), w00 = static_cast<float>(1 - dh - (dw - dh * dw));
                        const uint16_t* p00 = &W.pos[(static_cast<size_t>(hf) * side + wf) * D];
                        const uint16_t* p01 = &W.pos[(static_cast<size_t>(hf) * side + wc) * D];
                        const uint16_t* p10 = &W.pos[(static_cast<size_t>(hc) * side + wf) * D];
                        const uint16_t* p11 = &W.pos[(static_cast<size_t>(hc) * side + wc) * D];
                        float* xp = &x[(((static_cast<size_t>(br) * (gw / M2) + bc) * M2 + dy) * M2 + dx) * D];
                        for (int i = 0; i < D; ++i) xp[i] += bf16f(p00[i]) * w00 + bf16f(p01[i]) * w01 + bf16f(p10[i]) * w10 + bf16f(p11[i]) * w11;
                    }
    }
    if (ck) ck->embed = x;
    // 2-D rope tables: row angles on head dims 0..17, column angles on 18..35; dim j pairs with j + 36 (rotate_half)
    const int half = hd / 2, nf = half / 2;   // 36, 18
    std::vector<float> cr(static_cast<size_t>(std::max(gh, gw)) * nf), sr(cr.size());
    for (int p = 0; p < std::max(gh, gw); ++p)
        for (int f = 0; f < nf; ++f) {
            const double inv = 1.0 / std::pow(10000.0, static_cast<double>(2 * f) / half);
            cr[static_cast<size_t>(p) * nf + f] = static_cast<float>(std::cos(p * inv));
            sr[static_cast<size_t>(p) * nf + f] = static_cast<float>(std::sin(p * inv));
        }
    std::vector<int> prow(static_cast<size_t>(S)), pcol(static_cast<size_t>(S));
    for (int br = 0; br < gh / M2; ++br)
        for (int bc = 0; bc < gw / M2; ++bc)
            for (int dy = 0; dy < M2; ++dy)
                for (int dx = 0; dx < M2; ++dx) {
                    const size_t i = ((static_cast<size_t>(br) * (gw / M2) + bc) * M2 + dy) * M2 + dx;
                    prow[i] = br * M2 + dy;
                    pcol[i] = bc * M2 + dx;
                }
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int QB = 64;
    for (int il = 0; il < c.depth; ++il) {
        const VisionBlock& B = W.blk[static_cast<size_t>(il)];
        layer_norm_rows(pool, x.data(), B.n1w.data(), B.n1b.data(), h.data(), S, D, c.eps);
        gemm(pool, S, 3 * D, D, h.data(), D, WSrc{B.qkv_w.data(), true, false, D}, B.qkv_b.data(), qkv.data(), 3 * D, false, scratch);
        pool.run(S, [&](int s, int) {
            float* row = &qkv[static_cast<size_t>(s) * 3 * D];
            const float* cc = &cr[0];
            for (int part = 0; part < 2; ++part)                       // q then k
                for (int hh = 0; hh < H; ++hh) {
                    float* v = row + part * D + hh * hd;
                    for (int j = 0; j < half; ++j) {
                        const int pos = j < nf ? prow[static_cast<size_t>(s)] : pcol[static_cast<size_t>(s)];
                        const float co = cc[static_cast<size_t>(pos) * nf + (j % nf)], si = sr[static_cast<size_t>(pos) * nf + (j % nf)];
                        const float a = v[j], b = v[j + half];
                        v[j] = a * co - b * si;
                        v[j + half] = b * co + a * si;
                    }
                }
        });
        // full attention inside the picture: pack K and V once per head, then tile query rows
        const int np_k = (S + kNR - 1) / kNR, np_v = (hd + kNR - 1) / kNR;
        pool.run(H, [&](int hh, int) {
            thread_local std::vector<float> pk, pv, sc, inv;
            pk.resize(static_cast<size_t>(np_k) * hd * kNR);
            pv.resize(static_cast<size_t>(np_v) * S * kNR);
            sc.resize(static_cast<size_t>(QB) * S);
            inv.resize(static_cast<size_t>(QB));
            const WSrc Kw{&qkv[static_cast<size_t>(D) + hh * hd], false, false, 3 * D};
            const WSrc Vw{&qkv[static_cast<size_t>(2) * D + hh * hd], false, true, 3 * D};
            for (int pi = 0; pi < np_k; ++pi)
                pack_panel(Kw, pi * kNR, std::min(kNR, S - pi * kNR), hd, pk.data() + static_cast<size_t>(pi) * hd * kNR);
            for (int pi = 0; pi < np_v; ++pi)
                pack_panel(Vw, pi * kNR, std::min(kNR, hd - pi * kNR), S, pv.data() + static_cast<size_t>(pi) * S * kNR);
            for (int q0 = 0; q0 < S; q0 += QB) {
                const int qn = std::min(QB, S - q0);
                const float* Qh = &qkv[static_cast<size_t>(q0) * 3 * D + hh * hd];
                gemm_packed_single(avx, qn, S, hd, Qh, 3 * D, pk.data(), sc.data(), S);
                for (int r = 0; r < qn; ++r) {
                    float* s = &sc[static_cast<size_t>(r) * S];
#ifdef L32V_X86
                    if (avx) { softmax_row_avx2(s, S, scale, inv[static_cast<size_t>(r)]); continue; }
#endif
                    float mx = s[0];
                    for (int j = 1; j < S; ++j) mx = std::max(mx, s[j]);
                    float sum = 0;
                    for (int j = 0; j < S; ++j) { s[j] = std::exp((s[j] - mx) * scale); sum += s[j]; }
                    inv[static_cast<size_t>(r)] = 1.0f / sum;
                }
                float* O = &att[static_cast<size_t>(q0) * D + hh * hd];
                gemm_packed_single(avx, qn, hd, S, sc.data(), S, pv.data(), O, D);
                for (int r = 0; r < qn; ++r)
                    for (int d = 0; d < hd; ++d) O[static_cast<size_t>(r) * D + d] *= inv[static_cast<size_t>(r)];
            }
        });
        gemm(pool, S, D, D, att.data(), D, WSrc{B.proj_w.data(), true, false, D}, B.proj_b.data(), x.data(), D, true, scratch);
        layer_norm_rows(pool, x.data(), B.n2w.data(), B.n2b.data(), h.data(), S, D, c.eps);
        gemm(pool, S, F, D, h.data(), D, WSrc{B.fc1_w.data(), true, false, D}, B.fc1_b.data(), mlp.data(), F, false, scratch);
        pool.run((S + 15) / 16, [&](int blk, int) {
            const size_t a = static_cast<size_t>(blk) * 16 * F, b = std::min(static_cast<size_t>(S) * F, a + static_cast<size_t>(16) * F);
#ifdef L32V_X86
            if (avx) { gelu_tanh_slice_avx2(mlp.data(), a, b); return; }
#endif
            for (size_t i = a; i < b; ++i) mlp[i] = gelu_tanh_f(mlp[i]);
        });
        gemm(pool, S, D, F, mlp.data(), F, WSrc{B.fc2_w.data(), true, false, F}, B.fc2_b.data(), x.data(), D, true, scratch);
        if (ck) {
            if (il == 0) ck->blk0 = x;
            if (il == 13) ck->blk13 = x;
            if (il == 26) ck->blk26 = x;
        }
    }
    layer_norm_rows(pool, x.data(), W.merger_w.data(), W.merger_b.data(), h.data(), S, D, c.eps);   // [S, 1152] == [S/4, 4608] (4 consecutive patches per merged token)
    if (ck) ck->merged = h;
    const int T = S / (M2 * M2), MD = c.merged_dim(), O = c.out_dim, MID = c.mid();
    std::vector<float> p0(static_cast<size_t>(T) * MID);
    gemm(pool, T, MID, MD, h.data(), MD, WSrc{W.lp0_w.data(), true, false, MD}, W.lp0_b.data(), p0.data(), MID, false, scratch);
    for (float& v : p0) v = gelu_erf_f(v);
    out.assign(static_cast<size_t>(T) * O, 0.0f);
    gemm(pool, T, O, MID, p0.data(), MID, WSrc{W.lp2_w.data(), true, false, MID}, W.lp2_b.data(), out.data(), O, false, scratch);
    return true;
}

// ================================================================================================ prompt side
bool vision_expand_pads(const VisionCfg& c, const std::vector<int>& ids, const std::vector<int>& tokens_per_image, int newline_id, std::vector<int>& out, std::string& err) {
    size_t pads = 0;
    for (int t : ids) pads += t == c.image_token;
    if (pads != tokens_per_image.size()) { err = std::to_string(tokens_per_image.size()) + " pictures for " + std::to_string(pads) + " image placeholders"; return false; }
    out.clear();
    size_t k = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != c.image_token) { out.push_back(ids[i]); continue; }
        // the template writes <|vision_start|><|image_pad|><|vision_end|>; the processor puts the run between start and end and a "\n" after the end token
        const bool wrapped = !out.empty() && out.back() == c.start_token && i + 1 < ids.size() && ids[i + 1] == c.end_token;
        if (!wrapped) { err = "an image placeholder is not wrapped in <|vision_start|> ... <|vision_end|>"; return false; }
        out.insert(out.end(), static_cast<size_t>(tokens_per_image[k++]), c.image_token);
        out.push_back(ids[++i]);
        if (newline_id >= 0) out.push_back(newline_id);
    }
    return true;
}

bool vision_mrope_positions(const VisionCfg& c, const std::vector<int>& ids, const std::vector<std::pair<int, int>>& grids, MmPositions& out, std::string& err) {
    const int n = static_cast<int>(ids.size());
    for (int a = 0; a < 3; ++a) out.p[a].assign(static_cast<size_t>(n), 0);
    int next = 0;
    size_t k = 0;
    out.active = !grids.empty();
    for (int i = 0; i < n;) {
        if (ids[static_cast<size_t>(i)] != c.image_token) {
            for (int a = 0; a < 3; ++a) out.p[a][static_cast<size_t>(i)] = next;
            ++next;
            ++i;
            continue;
        }
        int j = i;
        while (j < n && ids[static_cast<size_t>(j)] == c.image_token) ++j;
        if (k >= grids.size()) { err = "the prompt has more image runs than pictures"; return false; }
        const int lh = grids[k].first / c.merge, lw = grids[k].second / c.merge;
        if (j - i != lh * lw) { err = "picture " + std::to_string(k + 1) + ": the prompt has " + std::to_string(j - i) + " image-pad tokens, the picture needs " + std::to_string(lh * lw); return false; }
        const int t = next;
        for (int r = 0; r < lh; ++r)
            for (int cc = 0; cc < lw; ++cc) {
                const size_t idx = static_cast<size_t>(i + r * lw + cc);
                out.p[0][idx] = t;
                out.p[1][idx] = t + r - (lh - 1) / 2;       // "body diagonal": centred on the T position
                out.p[2][idx] = t + cc - (lw - 1) / 2;
            }
        next = t + 1;
        i = j;
        ++k;
    }
    if (k != grids.size()) { err = "the prompt has " + std::to_string(k) + " image runs but " + std::to_string(grids.size()) + " pictures"; return false; }
    out.delta = next - n;
    return true;
}

// Qwen's processor layout (what strata's GENI path does for the same model): a picture of lh x lw merged tokens at position p has t = p, h = p + row, w = p + col; the text after it starts at
// p + max(lh, lw).  Text: the three axes equal the running position.
bool vision_mrope_positions_qwen(const VisionCfg& c, const std::vector<int>& ids, const std::vector<std::pair<int, int>>& grids, MmPositions& out, std::string& err) {
    const int n = static_cast<int>(ids.size());
    for (int a = 0; a < 3; ++a) out.p[a].assign(static_cast<size_t>(n), 0);
    int next = 0;
    size_t k = 0;
    out.active = !grids.empty();
    for (int i = 0; i < n;) {
        if (ids[static_cast<size_t>(i)] != c.image_token) {
            for (int a = 0; a < 3; ++a) out.p[a][static_cast<size_t>(i)] = next;
            ++next;
            ++i;
            continue;
        }
        int j = i;
        while (j < n && ids[static_cast<size_t>(j)] == c.image_token) ++j;
        if (k >= grids.size()) { err = "the prompt has more image runs than pictures"; return false; }
        const int lh = grids[k].first / c.merge, lw = grids[k].second / c.merge;
        if (j - i != lh * lw) { err = "picture " + std::to_string(k + 1) + ": the prompt has " + std::to_string(j - i) + " image-pad tokens, the picture needs " + std::to_string(lh * lw); return false; }
        for (int r = 0; r < lh; ++r)
            for (int cc = 0; cc < lw; ++cc) {
                const size_t idx = static_cast<size_t>(i + r * lw + cc);
                out.p[0][idx] = next;
                out.p[1][idx] = next + r;
                out.p[2][idx] = next + cc;
            }
        next += std::max(lh, lw);
        i = j;
        ++k;
    }
    if (k != grids.size()) { err = "the prompt has " + std::to_string(k) + " image runs but " + std::to_string(grids.size()) + " pictures"; return false; }
    out.delta = next - n;
    return true;
}

}  // namespace strata::ling32
