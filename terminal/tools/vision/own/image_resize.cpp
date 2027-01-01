// tools/vision/own/image_resize.cpp - picture sizing for the tower input: smart_resize, a Pillow-exact bicubic resize and the padded resize.
//
// Written from (a) the Hugging Face Qwen2-VL image-processor rule for smart_resize and (b) Pillow's documented resampling:
// Keys cubic filter with a = -0.5 and support 2 (widened by the scale factor when shrinking), weights normalised per output pixel
// and stored in 22-bit fixed point, a horizontal pass then a vertical pass over an 8-bit intermediate, round half up on the shift,
// clip to 0..255.  The result equals Pillow's Image.resize(size, Image.BICUBIC) on an 8-bit RGB picture byte for byte.
//
// Compile this file without float contraction (-ffp-contract=off): the filter weights are double expressions whose last bit
// can decide a fixed-point rounding.  (x86-64 builds without -mfma are fine as they are.)
#include "image_prep.h"
#include "image_resize_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace strata_vit {

namespace {

constexpr int kPrecisionBits = detail::kPrecisionBits;  // fixed-point fraction bits of the weights

#if defined(__x86_64__) || defined(_M_X64)
inline bool cpu_has_avx2_resize() {
    static const bool ok = [] {
#if defined(_MSC_VER)
        int info[4] = {};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuid(info, 1);
        if ((info[2] & (1 << 27)) == 0) return false;  // OSXSAVE
        if ((_xgetbv(0) & 6) != 6) return false;        // XMM + YMM
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;               // AVX2
#else
        return __builtin_cpu_supports("avx2");
#endif
    }();
    return ok;
}
#endif

// Keys cubic convolution kernel, a = -0.5
inline double cubic_weight(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) {
        double t = (a + 2.0) * x;
        t = t - (a + 3.0);
        t = t * x;
        t = t * x;
        return t + 1.0;
    }
    if (x < 2.0) {
        double t = x - 5.0;
        t = t * x;
        t = t + 8.0;
        t = t * x;
        t = t - 4.0;
        return t * a;
    }
    return 0.0;
}

// weights of one pass along one axis: for output index o, the source span [first[o], first[o] + count[o]) and
// count[o] integer weights starting at w[o * stride]
using Taps = detail::ResizeTaps;

Taps make_taps(int in_size, int out_size) {
    Taps t;
    const double scale = (double)in_size / (double)out_size;
    const double filter_scale = scale < 1.0 ? 1.0 : scale;
    const double support = 2.0 * filter_scale;
    t.stride = (int)std::ceil(support) * 2 + 1;
    t.first.assign((size_t)out_size, 0);
    t.count.assign((size_t)out_size, 0);
    t.w.assign((size_t)out_size * (size_t)t.stride, 0);
    std::vector<double> real((size_t)t.stride);
    const double inv_fs = 1.0 / filter_scale;
    for (int o = 0; o < out_size; ++o) {
        const double center = (o + 0.5) * scale;
        int lo = (int)(center - support + 0.5);
        if (lo < 0) lo = 0;
        int hi = (int)(center + support + 0.5);
        if (hi > in_size) hi = in_size;
        const int n = hi - lo;
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const double v = cubic_weight((i + lo - center + 0.5) * inv_fs);
            real[(size_t)i] = v;
            sum += v;
        }
        int32_t* dst = &t.w[(size_t)o * (size_t)t.stride];
        for (int i = 0; i < n; ++i) {
            double v = real[(size_t)i];
            if (sum != 0.0) v = v / sum;
            // scale to fixed point, round half away from zero, truncate
            dst[i] = v < 0.0 ? (int32_t)(-0.5 + v * (double)(1 << kPrecisionBits)) : (int32_t)(0.5 + v * (double)(1 << kPrecisionBits));
        }
        t.first[(size_t)o] = lo;
        t.count[(size_t)o] = n;
    }
    return t;
}

inline uint8_t clip_fixed(int64_t acc) {
    const int64_t v = acc >> kPrecisionBits;  // arithmetic shift: floor
    return v < 0 ? 0 : (v > 255 ? 255 : (uint8_t)v);
}

// one pass along x: src (w x h) -> dst (out_w x h)
void pass_x(const uint8_t* src, int w, int h, uint8_t* dst, int out_w) {
    const Taps t = make_taps(w, out_w);
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_avx2_resize()) {
        detail::pass_x_avx2(src, w, h, dst, out_w, t);
        return;
    }
#endif
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = src + (size_t)y * w * 3;
        uint8_t* orow = dst + (size_t)y * out_w * 3;
        for (int o = 0; o < out_w; ++o) {
            const int32_t* k = &t.w[(size_t)o * (size_t)t.stride];
            const int n = t.count[(size_t)o];
            const uint8_t* p = row + (size_t)t.first[(size_t)o] * 3;
            int64_t a0 = (int64_t)1 << (kPrecisionBits - 1), a1 = a0, a2 = a0;
            for (int i = 0; i < n; ++i) {
                a0 += (int64_t)p[3 * i + 0] * k[i];
                a1 += (int64_t)p[3 * i + 1] * k[i];
                a2 += (int64_t)p[3 * i + 2] * k[i];
            }
            orow[3 * o + 0] = clip_fixed(a0);
            orow[3 * o + 1] = clip_fixed(a1);
            orow[3 * o + 2] = clip_fixed(a2);
        }
    }
}

// one pass along y: src (w x h) -> dst (w x out_h)
void pass_y(const uint8_t* src, int w, int h, uint8_t* dst, int out_h) {
    const Taps t = make_taps(h, out_h);
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_avx2_resize()) {
        detail::pass_y_avx2(src, w, out_h, dst, t);
        return;
    }
#endif
    const size_t rb = (size_t)w * 3;
    for (int o = 0; o < out_h; ++o) {
        const int32_t* k = &t.w[(size_t)o * (size_t)t.stride];
        const int n = t.count[(size_t)o];
        const uint8_t* base = src + (size_t)t.first[(size_t)o] * rb;
        uint8_t* orow = dst + (size_t)o * rb;
        for (size_t x = 0; x < rb; ++x) {
            int64_t a = (int64_t)1 << (kPrecisionBits - 1);
            for (int i = 0; i < n; ++i) a += (int64_t)base[(size_t)i * rb + x] * k[i];
            orow[x] = clip_fixed(a);
        }
    }
}

}  // namespace

Size2 smart_resize(int w, int h, int align, int min_pixels, int max_pixels) {
    if (w <= 0 || h <= 0 || align <= 0) return Size2{0, 0};
    const float wf = (float)w, hf = (float)h, af = (float)align;
    int w_bar = std::max(align, (int)std::round(wf / af) * align);
    int h_bar = std::max(align, (int)std::round(hf / af) * align);
    const int64_t area = (int64_t)h_bar * (int64_t)w_bar;
    if (max_pixels > 0 && area > (int64_t)max_pixels) {
        const float beta = std::sqrt((hf * wf) / (float)max_pixels);
        h_bar = std::max(align, (int)std::floor(hf / beta / af) * align);
        w_bar = std::max(align, (int)std::floor(wf / beta / af) * align);
    } else if (min_pixels > 0 && area < (int64_t)min_pixels) {
        const float beta = std::sqrt((float)min_pixels / (hf * wf));
        h_bar = (int)std::ceil(hf * beta / af) * align;
        w_bar = (int)std::ceil(wf * beta / af) * align;
    }
    return Size2{w_bar, h_bar};
}

namespace {
// Exact IEEE-754 / Python 3 round(n / align) ties-to-even for positive integers.
inline int round_ties_to_even_div(int n, int align) {
    const int q = n / align;
    const int r = n % align;
    const int twice = r * 2;
    if (twice > align || (twice == align && (q & 1) != 0)) return q + 1;
    return q;
}
}  // namespace

Size2 smart_resize_hf(int w, int h, int align, int min_pixels, int max_pixels) {
    if (w <= 0 || h <= 0 || align <= 0) return Size2{0, 0};
    const double wd = (double)w, hd = (double)h, ad = (double)align;
    int w_bar = std::max(align, round_ties_to_even_div(w, align) * align);
    int h_bar = std::max(align, round_ties_to_even_div(h, align) * align);
    const int64_t area = (int64_t)h_bar * (int64_t)w_bar;
    if (max_pixels > 0 && area > (int64_t)max_pixels) {
        const double beta = std::sqrt((hd * wd) / (double)max_pixels);
        h_bar = std::max(align, (int)std::floor(hd / beta / ad) * align);
        w_bar = std::max(align, (int)std::floor(wd / beta / ad) * align);
    } else if (min_pixels > 0 && area < (int64_t)min_pixels) {
        const double beta = std::sqrt((double)min_pixels / (hd * wd));
        h_bar = std::max(align, (int)std::ceil(hd * beta / ad) * align);
        w_bar = std::max(align, (int)std::ceil(wd * beta / ad) * align);
    }
    return Size2{w_bar, h_bar};
}

void resize_bicubic(const ImageU8& src, ImageU8& dst, int target_w, int target_h) {
    if (src.w <= 0 || src.h <= 0 || target_w <= 0 || target_h <= 0 || src.rgb.size() < (size_t)src.w * src.h * 3) {
        dst.w = dst.h = 0;
        dst.rgb.clear();
        return;
    }
    const bool need_x = target_w != src.w;
    const bool need_y = target_h != src.h;
    ImageU8 out;
    out.w = target_w;
    out.h = target_h;
    if (!need_x && !need_y) {
        out.rgb.assign(src.rgb.begin(), src.rgb.begin() + (size_t)src.w * src.h * 3);
    } else if (need_x && !need_y) {
        out.rgb.resize((size_t)target_w * target_h * 3);
        pass_x(src.rgb.data(), src.w, src.h, out.rgb.data(), target_w);
    } else if (!need_x && need_y) {
        out.rgb.resize((size_t)target_w * target_h * 3);
        pass_y(src.rgb.data(), src.w, src.h, out.rgb.data(), target_h);
    } else {
        std::vector<uint8_t> mid((size_t)target_w * src.h * 3);
        pass_x(src.rgb.data(), src.w, src.h, mid.data(), target_w);
        out.rgb.resize((size_t)target_w * target_h * 3);
        pass_y(mid.data(), target_w, src.h, out.rgb.data(), target_h);
    }
    dst = std::move(out);  // src may alias dst
}

void resize_pad_ceil(const ImageU8& src, ImageU8& dst, Size2 target) {
    if (src.w <= 0 || src.h <= 0 || target.w <= 0 || target.h <= 0) {
        dst.w = dst.h = 0;
        dst.rgb.clear();
        return;
    }
    const double r = std::min((double)target.w / (double)src.w, (double)target.h / (double)src.h);
    const int nw = std::min(target.w, (int)std::ceil((double)src.w * r));
    const int nh = std::min(target.h, (int)std::ceil((double)src.h * r));
    ImageU8 res;
    resize_bicubic(src, res, nw, nh);
    ImageU8 out;
    out.w = target.w;
    out.h = target.h;
    if (nw == target.w && nh == target.h) {
        out.rgb = std::move(res.rgb);
    } else {
        out.rgb.assign((size_t)target.w * target.h * 3, 0);
        const int left = (target.w - nw) / 2;
        const int top = (target.h - nh) / 2;
        for (int y = 0; y < nh; ++y)
            std::memcpy(&out.rgb[((size_t)(y + top) * target.w + left) * 3], &res.rgb[(size_t)y * nw * 3], (size_t)nw * 3);
    }
    dst = std::move(out);
}

}  // namespace strata_vit
