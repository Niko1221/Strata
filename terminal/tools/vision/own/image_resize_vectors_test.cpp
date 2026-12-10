// image_resize_vectors_test: smart_resize, resize_bicubic and resize_pad_ceil (image_resize.cpp) against the frozen vectors:
//   smart_resize.expected.txt        "smart w h align min max -> w' h'" (44 lines)
//   <pic>.<tw>x<th>.resize.expected.rgb   Pillow 12.1.0 Image.resize((tw, th), Image.BICUBIC) of <pic>.rgb
//   <pic>.<tw>x<th>.pad.expected.rgb      the pad rule on top (black canvas, centred)
// usage: image_resize_vectors_test [<image-vectors dir>]   (default: $STRATA_CLEAN_P2_DATA/image-vectors)
#include "image_prep.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace strata_vit;
namespace fs = std::filesystem;

static bool slurp(const fs::path& p, std::vector<uint8_t>& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

int main(int argc, char** argv) {
    std::string dir;
    if (argc > 1) dir = argv[1];
    else if (const char* e = std::getenv("STRATA_CLEAN_P2_DATA")) dir = std::string(e) + "/image-vectors";
    else dir = "tests/data/clean_p2/image-vectors";
    int fail = 0, ncase = 0;
    const bool fuzz = argc > 2 && std::string(argv[2]) == "fuzz";   // a directory of generated cases (image_resize_fuzz.py): no smart_resize file, any case count

    if (!fuzz) {   // smart_resize
        std::ifstream f(fs::path(dir) / "smart_resize.expected.txt");
        if (!f) { std::printf("FAIL: cannot open smart_resize.expected.txt in %s\n", dir.c_str()); return 1; }
        std::string tag, arrow;
        int w, h, a, mn, mx, ew, eh;
        int n = 0, bad = 0;
        while (f >> tag >> w >> h >> a >> mn >> mx >> arrow >> ew >> eh) {
            const Size2 s = smart_resize(w, h, a, mn, mx);
            ++n;
            if (s.w != ew || s.h != eh) {
                ++bad;
                std::printf("FAIL smart %d %d %d %d %d -> %d %d, want %d %d\n", w, h, a, mn, mx, s.w, s.h, ew, eh);
            }
        }
        const Size2 z = smart_resize(0, 5, 32, 0, 0), z2 = smart_resize(5, -1, 32, 0, 0);
        if (!(z == Size2{0, 0}) || !(z2 == Size2{0, 0})) { ++bad; std::printf("FAIL non-positive input must give 0 0\n"); }
        std::printf("%s smart_resize: %d vectors\n", (bad || n != 44) ? "FAIL" : "ok  ", n);
        if (bad || n != 44) ++fail;
    }

    for (const auto& ent : fs::directory_iterator(dir)) {
        const std::string fn = ent.path().filename().string();
        const size_t e1 = fn.find(".expected.rgb");
        if (e1 == std::string::npos) continue;
        // <pic>.<tw>x<th>.<mode>.expected.rgb ; pic = g<W>x<H>
        const std::string stem = fn.substr(0, e1);
        const size_t m = stem.rfind('.');
        const std::string mode = stem.substr(m + 1);
        const std::string rest = stem.substr(0, m);
        const size_t t = rest.rfind('.');
        const std::string pic = rest.substr(0, t), tgt = rest.substr(t + 1);
        int pw = 0, ph = 0, tw = 0, th = 0;
        if (std::sscanf(pic.c_str(), "g%dx%d", &pw, &ph) != 2 || std::sscanf(tgt.c_str(), "%dx%d", &tw, &th) != 2) continue;
        ImageU8 src;
        src.w = pw;
        src.h = ph;
        std::vector<uint8_t> want;
        if (!slurp(fs::path(dir) / (pic + ".rgb"), src.rgb) || !slurp(ent.path(), want)) { std::printf("FAIL %s: unreadable\n", fn.c_str()); ++fail; continue; }
        ImageU8 got;
        if (mode == "resize") resize_bicubic(src, got, tw, th);
        else if (mode == "pad") resize_pad_ceil(src, got, Size2{tw, th});
        else continue;
        ++ncase;
        size_t bad = 0;
        if (got.w != tw || got.h != th || got.rgb.size() != want.size()) bad = (size_t)-1;
        else for (size_t i = 0; i < want.size(); ++i) bad += (got.rgb[i] != want[i]);
        std::printf("%s %-6s %-9s %dx%d -> %dx%d%s\n", bad ? "FAIL" : "ok  ", mode.c_str(), pic.c_str(), pw, ph, tw, th, bad ? " (bytes differ)" : "");
        if (bad) ++fail;
    }
    // no padding when the shape already fits; src may alias dst
    {
        ImageU8 s;
        s.w = 4; s.h = 4; s.rgb.assign(48, 77);
        ImageU8 d;
        resize_pad_ceil(s, d, Size2{4, 4});
        bool ok = d.w == 4 && d.h == 4 && d.rgb == s.rgb;
        resize_bicubic(s, s, 8, 8);
        ok = ok && s.w == 8 && s.h == 8 && s.rgb.size() == 192;
        for (uint8_t v : s.rgb) ok = ok && v == 77;
        std::printf("%s identity / alias checks\n", ok ? "ok  " : "FAIL");
        if (!ok) ++fail;
    }
    std::printf("%s (%d picture cases, %d failure(s))\n", fail ? "FAILED" : "PASSED", ncase, fail);
    return (fail || (!fuzz && ncase != 17)) ? 1 : 0;
}
