// tools/vision/own/test_image_prep.cpp - own_prep_check: our picture preparation against mtmd's, bit for bit.
//
//   strata-vision-own-prep-check <mmproj.gguf> <oracle dir> <min_tokens> <max_tokens> <image> [<image> ...]
// The oracle files come from strata-vision-prep-oracle (oracle_prep.cpp) run with the same limits.  For every image: our decode, smart_resize,
// bicubic resize with padding and normalisation must reproduce mtmd's float buffer exactly (same size, every value equal).
// Without images it only runs the self-checks of smart_resize.
#include "image_prep.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata_vit;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static std::string base_name(const std::string& p) {
    const size_t s = p.find_last_of("/\\");
    return s == std::string::npos ? p : p.substr(s + 1);
}

int main(int argc, char** argv) {
    // --- transparency goes onto white: a 2 x 1 PNG, RGBA {0,0,0,0} (transparent, black below) and {200,100,0,128} ---
    {
        const uint8_t png[] = {
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02,
            0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0xf4, 0x22, 0x7f, 0x8a, 0x00, 0x00, 0x00, 0x0f, 0x49, 0x44, 0x41,
            0x54, 0x78, 0xda, 0x63, 0x60, 0x00, 0x82, 0x13, 0x29, 0x0c, 0x0d, 0x00, 0x04, 0xd5, 0x01, 0xad, 0x45, 0xf9, 0x2e, 0x38,
            0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
        };
        ImageU8 im;
        std::string err;
        CHECK(image_decode(png, sizeof png, im, err));
        CHECK(im.w == 2 && im.h == 1 && im.rgb == (std::vector<uint8_t>{255, 255, 255, 227, 177, 127}));
    }
    // --- smart_resize self-checks (the 32-aligned sides and the pixel bounds) ---
    {
        const int align = 32, mn = 8 * 1024, mx = 4096 * 1024;
        for (int w : {1, 2, 31, 33, 64, 100, 640, 800, 1000, 1024, 3000, 4000, 8000, 20000})
            for (int h : {1, 3, 32, 45, 90, 400, 450, 517, 1024, 3000, 8000}) {
                const Size2 s = smart_resize(w, h, align, mn, mx);
                CHECK(s.w >= align && s.h >= align && s.w % align == 0 && s.h % align == 0);
                CHECK((long long) s.w * s.h <= (long long) mx + 2LL * align * (s.w + s.h));   // the floor of each side can only shrink it
                if ((long long) w * h * 4 >= mn && (long long) w * h <= mx / 2) CHECK((long long) s.w * s.h >= mn / 2);
            }
        CHECK(smart_resize(640, 400, 32, 8192, 4194304) == (Size2{640, 416}));
        CHECK(smart_resize(1024, 1024, 32, 8192, 4194304) == (Size2{1024, 1024}));
        CHECK(smart_resize(64, 48, 32, 8192, 4194304).w * smart_resize(64, 48, 32, 8192, 4194304).h >= 8192);
        CHECK(smart_resize(0, 5, 32, 8192, 4194304) == (Size2{0, 0}));
    }
    // --- Qwen4 cleanroom HF smart_resize_hf + direct bicubic resize (F26) ---
    {
        const int align = 32, mn = 8 * 1024, mx = 4096 * 1024;
        // Primary F26 regression: 672x336 (336/32 = 10.5 -> ties-to-even 10 -> 320)
        CHECK(smart_resize_hf(672, 336, align, mn, mx) == (Size2{672, 320}));
        // Portrait symmetry: 336x672 -> 320x672
        CHECK(smart_resize_hf(336, 672, align, mn, mx) == (Size2{320, 672}));
        // Tie directions (align=32): odd half rounds up, even half rounds down (0 clamped to align)
        CHECK(smart_resize_hf(16, 320, align, 0, mx) == (Size2{32, 320}));     // 0.5 -> 0 -> clamped 32
        CHECK(smart_resize_hf(48, 320, align, 0, mx) == (Size2{64, 320}));     // 1.5 -> 2 -> 64
        CHECK(smart_resize_hf(80, 320, align, 0, mx) == (Size2{64, 320}));     // 2.5 -> 2 -> 64
        CHECK(smart_resize_hf(112, 320, align, 0, mx) == (Size2{128, 320}));   // 3.5 -> 4 -> 128
        CHECK(smart_resize_hf(144, 320, align, 0, mx) == (Size2{128, 320}));   // 4.5 -> 4 -> 128
        CHECK(smart_resize_hf(336, 320, align, 0, mx) == (Size2{320, 320}));   // 10.5 -> 10 -> 320
        CHECK(smart_resize_hf(368, 320, align, 0, mx) == (Size2{384, 320}));   // 11.5 -> 12 -> 384
        CHECK(smart_resize_hf(400, 640, align, 0, mx) == (Size2{384, 640}));   // 12.5 -> 12 -> 384
        // Non-power-of-two align (28): 14->28, 42->56, 70->56
        CHECK(smart_resize_hf(42, 70, 28, 0, mx) == (Size2{56, 56}));
        CHECK(smart_resize_hf(0, 5, align, mn, mx) == (Size2{0, 0}));

        // Token cap downscale & upscale
        const Size2 cap_hi = smart_resize_hf(1920, 1080, align, mn, 1024 * 1024);
        CHECK(cap_hi == (Size2{1344, 768}));
        CHECK((long long) cap_hi.w * cap_hi.h <= 1024LL * 1024LL);
        const Size2 cap_lo = smart_resize_hf(64, 48, align, mn, mx);
        CHECK(cap_lo.w % align == 0 && cap_lo.h % align == 0 && (long long) cap_lo.w * cap_lo.h >= mn);

        // White-image zero-padding check for Qwen4 (hf_direct_resize=true) vs legacy geometry unchanged (hf_direct_resize=false)
        VitGeometry g_q4;
        g_q4.patch = 16; g_q4.merge = 2; g_q4.out_dim = 2048; g_q4.hf_direct_resize = true;
        VitGeometry g_legacy;
        g_legacy.patch = 16; g_legacy.merge = 2; g_legacy.out_dim = 2560; g_legacy.hf_direct_resize = false;

        ImageU8 white;
        white.w = 672; white.h = 336;
        white.rgb.assign((size_t) white.w * white.h * 3, 255);

        PreparedImage prep_q4, prep_legacy;
        ImageU8 res_q4, res_legacy;
        std::string err_q4, err_legacy;
        CHECK(prepare_image(white, g_q4, 8, 4096, prep_q4, err_q4, &res_q4));
        CHECK(prep_q4.w == 672 && prep_q4.h == 320);
        bool any_nonwhite = false;
        for (uint8_t px : res_q4.rgb) if (px != 255) { any_nonwhite = true; break; }
        CHECK(!any_nonwhite);
        for (float v : prep_q4.chw) if (std::fabs(v - 1.0f) > 1e-6f) { any_nonwhite = true; break; }
        CHECK(!any_nonwhite);

        // Legacy geometry (Qwen3.8-Flash-Next, hf_direct_resize=false) keeps exact legacy sizing + padding unchanged
        CHECK(prepared_size(672, 336, g_legacy, 8, 4096) == (Size2{672, 352}));
        CHECK(prepared_size(640, 400, g_legacy, 8, 4096) == (Size2{640, 416}));
        CHECK(prepare_image(white, g_legacy, 8, 4096, prep_legacy, err_legacy, &res_legacy));
        CHECK(prep_legacy.w == 672 && prep_legacy.h == 352);
        CHECK(res_legacy.rgb[0] == 0 && res_legacy.rgb[1] == 0 && res_legacy.rgb[2] == 0);   // legacy black top border intact
    }
    if (argc < 6) {
        std::printf(g_fail ? "own_prep_check: %d FAILED\n" : "own_prep_check: self-checks ok\n", g_fail);
        return g_fail ? 1 : 0;
    }

    const std::string mmproj = argv[1], dir = argv[2];
    const int min_t = std::atoi(argv[3]), max_t = std::atoi(argv[4]);
    Gguf gg;
    std::string err;
    VitGeometry geo;
    if (!gg.open(mmproj, err) || !vit_geometry_from_gguf(gg, geo, err)) { std::printf("FAIL %s: %s\n", mmproj.c_str(), err.c_str()); return 1; }

    int same = 0, total = 0;
    for (int a = 5; a < argc; ++a) {
        const std::string img = argv[a];
        ++total;
        ImageU8 src, resized;
        PreparedImage prep;
        if (!image_load_file(img, src, err) || !prepare_image(src, geo, min_t, max_t, prep, err, &resized)) {
            std::printf("FAIL %s: %s\n", img.c_str(), err.c_str());
            ++g_fail;
            continue;
        }
        const std::string path = dir + "/" + base_name(img) + "." + std::to_string(min_t) + "." + std::to_string(max_t) + ".prep";
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { std::printf("FAIL %s: no oracle file %s\n", img.c_str(), path.c_str()); ++g_fail; continue; }
        int32_t hdr[2] = {0, 0};
        if (std::fread(hdr, sizeof hdr, 1, f) != 1) { std::printf("FAIL %s: oracle header\n", img.c_str()); ++g_fail; std::fclose(f); continue; }
        std::vector<float> ref((size_t) hdr[0] * hdr[1] * 3);
        const bool got = std::fread(ref.data(), sizeof(float), ref.size(), f) == ref.size();
        std::fclose(f);
        if (!got) { std::printf("FAIL %s: oracle data short\n", img.c_str()); ++g_fail; continue; }
        if (hdr[0] != prep.w || hdr[1] != prep.h) {
            std::printf("FAIL %s: %dx%d -> ours %dx%d, mtmd %dx%d\n", img.c_str(), src.w, src.h, prep.w, prep.h, hdr[0], hdr[1]);
            ++g_fail;
            continue;
        }
        const size_t n = (size_t) prep.w * prep.h;
        size_t differ = 0;
        double maxd = 0;
        for (size_t i = 0; i < n; ++i)
            for (int c = 0; c < 3; ++c) {
                const float x = prep.chw[c * n + i], y = ref[i * 3 + c];
                if (std::memcmp(&x, &y, 4) != 0) { ++differ; maxd = std::fmax(maxd, std::fabs((double) x - y)); }
            }
        std::printf("%-28s %5dx%-5d -> %4dx%-4d (%d x %d tokens)  %s", base_name(img).c_str(), src.w, src.h, prep.w, prep.h, prep.w / geo.align(),
                    prep.h / geo.align(), differ ? "DIFFERS" : "identical");
        if (differ) std::printf(": %zu of %zu values, max |diff| %g", differ, n * 3, maxd);
        std::printf("\n");
        if (differ) ++g_fail; else ++same;
    }
    std::printf("own_prep_check: %d of %d pictures identical to mtmd (min_tokens %d, max_tokens %d)%s\n", same, total, min_t, max_t, g_fail ? ", FAILED" : "");
    return g_fail ? 1 : 0;
}
