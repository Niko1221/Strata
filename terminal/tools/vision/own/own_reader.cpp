// tools/vision/own/own_reader.cpp - see own_reader.h
#include "own_reader.h"

#include "cpu_caps.h"
#include "video_reader.h"
#include "vit_cpu.h"
#include "vit_ref.h"
#ifdef STRATA_VIT_GPU
#include "vit_gpu.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <thread>

namespace strata_vit {

namespace {

// "ENC <image> <out>": the image path ends at the last space before the output path (a path of the image may hold spaces)
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

// "ENCV <fps> <max_frames> <max_side> <pair_tokens> <total_tokens> <min_pair_tokens> <video> <out>": the numbers first, then the paths as for ENC
struct EncvArgs {
    double fps = 0;
    int max_frames = 0, max_side = 0, pair_tokens = 0, total_tokens = 0, min_pair_tokens = 0;
    std::string video, out;
};
bool parse_encv(const std::string& line, EncvArgs& a) {
    if (line.rfind("ENCV ", 0) != 0) return false;
    std::istringstream is(line.substr(5));
    if (!(is >> a.fps >> a.max_frames >> a.max_side >> a.pair_tokens >> a.total_tokens >> a.min_pair_tokens)) return false;
    std::string rest;
    std::getline(is, rest);
    rest.erase(0, rest.find_first_not_of(' '));
    return parse_enc("ENC " + rest, a.video, a.out);
}

// Area-average downscale of a frame to the size a frame pair of about pair_tokens tokens takes (one token per (patch * merge)^2 pixels), its
// longer side at most max_side; false (nothing done) when it already fits.  The tower's cost follows the pixel count: a 1080p frame would
// otherwise go to the picture limit.
bool fit_frame(const ImageU8& src, int max_side, int pair_tokens, int align, ImageU8& dst) {
    const int sx = src.w, sy = src.h;
    double scale = 1.0;
    if (max_side > 0) scale = std::min(scale, (double) max_side / std::max(sx, sy));
    if (pair_tokens > 0) scale = std::min(scale, std::sqrt((double) pair_tokens * align * align / ((double) sx * sy)));
    if (scale >= 1.0) return false;
    const int dx = std::max(align, (int) (sx * scale)), dy = std::max(align, (int) (sy * scale));
    dst.w = dx;
    dst.h = dy;
    dst.rgb.assign((size_t) dx * dy * 3, 0);
    for (int y = 0; y < dy; ++y) {
        const int y0 = (int) ((int64_t) y * sy / dy), y1 = std::max(y0 + 1, (int) ((int64_t) (y + 1) * sy / dy));
        for (int x = 0; x < dx; ++x) {
            const int x0 = (int) ((int64_t) x * sx / dx), x1 = std::max(x0 + 1, (int) ((int64_t) (x + 1) * sx / dx));
            uint32_t acc[3] = {0, 0, 0};
            for (int yy = y0; yy < y1; ++yy)
                for (int xx = x0; xx < x1; ++xx)
                    for (int c = 0; c < 3; ++c) acc[c] += src.rgb[((size_t) yy * sx + xx) * 3 + c];
            const uint32_t cnt = (uint32_t) ((y1 - y0) * (x1 - x0));
            for (int c = 0; c < 3; ++c) dst.rgb[((size_t) y * dx + x) * 3 + c] = (uint8_t) ((acc[c] + cnt / 2) / cnt);
        }
    }
    return true;
}

}  // namespace

bool own_reader_inject_failure(const char* point) {
    const char* v = std::getenv("STRATA_VIT_TEST_FAIL");
    return v && point && std::string(v) == point;
}

int own_reader_run(const OwnReaderOptions& o) {
    using clock = std::chrono::steady_clock;
    const auto load_t0 = clock::now();
    // every return before READY goes through here: an "ERR ..." line (the server then starts the CPU reader where this was the GPU one)
    auto fail = [](const std::string& msg, int code) {
        std::printf("ERR %s\n", msg.c_str());
        std::fflush(stdout);
        return code;
    };
    const std::string injected = " (injected for a test: STRATA_VIT_TEST_FAIL)";
#ifndef STRATA_VIT_GPU
    if (o.gpu) return fail("this build has no GPU backend for the own tower", 3);
#endif
    Gguf gg;
    VitGeometry geo;
    std::string err;
    if (!gg.open(o.mmproj, err) || !vit_geometry_from_gguf(gg, geo, err) || !vit_geometry_supported(geo, err))
        return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
    int threads = o.threads;
    std::unique_ptr<VitRef> cpu;
    std::unique_ptr<VitCpu> fast;
#ifdef STRATA_VIT_GPU
    std::unique_ptr<VitGpu> gpu;
    if (o.gpu) {
        std::string why;
        if (geo.head_dim > kVitGpuMaxHeadDim)
            return fail("this picture reader file has attention heads of size " + std::to_string(geo.head_dim) + "; the GPU picture reader handles up to " +
                            std::to_string(kVitGpuMaxHeadDim) + " (the CPU picture reader reads it)", 1);
        if (own_reader_inject_failure("gpu")) return fail("this picture reader found no GPU" + injected, 3);
        if (!VitGpu::available(why)) return fail("this picture reader found no GPU (" + why + ")", 3);
        gpu.reset(new VitGpu());
        // buffers for the warm-up picture below (2048 x 2048: 4,096 tokens at most, fewer under a lower limit): claimed now, before READY.  A larger limit
        // (the app allows up to 16,384 image tokens) grows them when such a picture comes: slower for that picture, never an error.
        const int tokens = std::min(o.max_tokens > 0 ? o.max_tokens : geo.max_tokens, 4096);
        if (!gpu->load(gg, geo, 0, tokens * 4, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        if (own_reader_inject_failure("load")) return fail("cannot load the vision encoder " + o.mmproj + injected, 1);   // after the load: its memory is freed on return
    }
#endif
    if (!o.gpu) {
        // the CPU path of the own tower is the fast tower (VitCpu); STRATA_VIT_CPU=ref selects the float32 reference (VitRef: the oracle, for tests)
        const char* sel = std::getenv("STRATA_VIT_CPU");
        if (!(sel && std::string(sel) == "ref")) {
            fast.reset(new VitCpu());
            if (!fast->load(gg, geo, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        } else {
            cpu.reset(new VitRef());
            if (!cpu->load(gg, geo, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        }
        if (own_reader_inject_failure("load")) return fail("cannot load the vision encoder " + o.mmproj + injected, 1);
        if (threads <= 0) threads = (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    }
    std::fprintf(stderr, "strata-vision: own tower (%s, %d layers, width %d) loaded in %.1f s, %s\n", geo.projector.c_str(), geo.layers, geo.width,
                 std::chrono::duration<double>(clock::now() - load_t0).count(), o.gpu ? "on the GPU" : ("on the CPU, " + std::to_string(threads) + " threads").c_str());
    auto encode = [&](const PreparedImage& prep, std::vector<float>& rows, int& nx, int& ny, std::string& e) {
#ifdef STRATA_VIT_GPU
        if (gpu) return gpu->encode(prep, rows, nx, ny, e);
#endif
        if (fast) return fast->encode(prep, threads, rows, nx, ny, e);
        return cpu->encode(prep, threads, rows, nx, ny, e);
    };
#ifdef STRATA_VIT_GPU
    if (gpu) {   // warm up at the largest picture before READY: the work buffers are taken now, not at the first real picture
        const auto w0 = clock::now();
        ImageU8 gray;
        gray.w = gray.h = 2048;
        gray.rgb.assign((size_t) 2048 * 2048 * 3, 128);
        PreparedImage wp;
        std::vector<float> rows;
        int nx = 0, ny = 0;
        err.clear();
        if (own_reader_inject_failure("warmup")) err = "out of GPU memory" + injected;
        if (err.empty() && prepare_image(gray, geo, o.min_tokens, o.max_tokens, wp, err) && encode(wp, rows, nx, ny, err))
            std::fprintf(stderr, "strata-vision: warmed up at %d image tokens in %.1f s, %.0f MiB of GPU memory\n", nx * ny,
                         std::chrono::duration<double>(clock::now() - w0).count(), (double) gpu->device_bytes() / 1048576.0);
        else
            return fail("the vision encoder failed its warm-up (" + err + ")", 1);
    }
#endif
    std::printf("READY %d own\n", geo.out_dim);   // the third word names the reader (a server reads only the start: "READY")
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        if (line.rfind("ENCV ", 0) == 0) {
            EncvArgs va;
            if (!parse_encv(line, va)) {
                std::printf("ERR expected: ENCV <fps> <max_frames> <max_side> <pair_tokens> <total_tokens> <min_pair_tokens> <video> <output>\n");
                std::fflush(stdout);
                continue;
            }
            const auto t0 = clock::now();
            VideoReader video;
            VideoInfo vi;
            if (!video.probe(va.video, o.ffmpeg_dir, vi, err)) { std::printf("ERR cannot read the video %s (%s)\n", va.video.c_str(), err.c_str()); std::fflush(stdout); continue; }
            // The plan, from the probed length: every frame at <fps> while the pairs fit the whole-video budget at <pair_tokens>; past that smaller
            // frames, down to <min_pair_tokens> per pair; past that fewer frames - a lower rate spreads them over the whole video (a cap alone would
            // keep only its start).  The cap below stays for a length ffprobe estimated short.
            double fps = va.fps > 0 ? va.fps : 4.0;
            const int n_probe = vi.duration > 0 ? (int) (vi.duration * fps + 0.5) : -1;
            const int want = n_probe > 0 ? n_probe : (va.max_frames > 0 ? va.max_frames : 64);
            int frames_plan = va.max_frames > 0 ? std::min(want, va.max_frames) : want;
            int pair_tok = va.pair_tokens;
            if (va.total_tokens > 0) {
                // 3% under the budget: frames are sized to the patch * merge grid, so a pair can come out a little over
                const int budget = (int) ((int64_t) va.total_tokens * 97 / 100);
                const int pairs = std::max(1, (frames_plan + 1) / 2);
                const int fit = budget / pairs;
                if (pair_tok <= 0 || fit < pair_tok) pair_tok = fit;
                if (pair_tok < va.min_pair_tokens) {
                    pair_tok = va.min_pair_tokens;
                    frames_plan = std::max(2, 2 * (budget / std::max(1, va.min_pair_tokens)));
                }
            }
            if (n_probe > frames_plan) fps = fps * frames_plan / n_probe;
            const int min_t = pair_tok > 0 ? std::min(o.min_tokens, pair_tok) : o.min_tokens;
            std::string e;
            if (!video.start(fps, e)) { std::printf("ERR cannot read the video %s (%s)\n", va.video.c_str(), e.c_str()); std::fflush(stdout); continue; }
            FILE* f = std::fopen(va.out.c_str(), "wb");
            if (!f) e = "cannot write " + va.out;
            // a pair at a time: read two frames, size them, encode the pair, write its record; an odd last frame is doubled, as the reference pads it
            std::string layout;
            int total = 0, pairs = 0, n_frames = 0;
            ImageU8 frame[2], small;
            PreparedImage prep, second;
            while (e.empty() && n_frames < frames_plan) {
                int got = 0;
                for (; got < 2 && n_frames + got < frames_plan && video.next(frame[got]); ++got) {}
                if (got == 0) break;
                for (int k = 0; k < got; ++k)
                    if (fit_frame(frame[k], va.max_side, pair_tok, geo.align(), small)) std::swap(frame[k], small);
                if (!prepare_image(frame[0], geo, min_t, o.max_tokens, prep, e) || (got == 2 && !prepare_image(frame[1], geo, min_t, o.max_tokens, second, e))) {
                    e = "the video could not be preprocessed (" + e + ")";
                    break;
                }
                prep.chw1 = got == 2 ? std::move(second.chw) : prep.chw;
                std::vector<float> rows;
                int nx = 0, ny = 0;
                if (!encode(prep, rows, nx, ny, e)) { e = "the vision encoder failed (" + e + ")"; break; }
                const int n = nx * ny;
                const int32_t hdr[5] = {0x31455653, n, nx, ny, geo.out_dim};
                if (std::fwrite(hdr, sizeof hdr, 1, f) != 1 || std::fwrite(rows.data(), sizeof(float) * (size_t) geo.out_dim, (size_t) n, f) != (size_t) n) {
                    e = "short write to " + va.out;
                    break;
                }
                // ffmpeg's fps filter returns output frame k at about (k + 0.5) / fps: the pair's time is its frames' mean
                const int a = n_frames, b = n_frames + got - 1;
                char item[48];
                std::snprintf(item, sizeof item, "%s%.1f:%d", layout.empty() ? "" : ";", (a + b + 1) / 2.0 / fps, n);
                layout += item;
                total += n;
                ++pairs;
                n_frames += got;
                if (got < 2) break;
            }
            video.close();
            if (f) std::fclose(f);
            if (e.empty() && pairs == 0) e = "the video has no frames";
            const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
            if (e.empty()) std::printf("OK %d %d %d %.0f\nLAYOUT %s\n", total, pairs, n_frames, ms, layout.c_str());
            else std::printf("ERR %s\n", e.c_str());
            std::fflush(stdout);
            continue;
        }
        std::string img, out;
        if (!parse_enc(line, img, out)) { std::printf("ERR expected: ENC <image> <output>\n"); std::fflush(stdout); continue; }
        const auto t0 = clock::now();
        ImageU8 src;
        PreparedImage prep;
        if (!image_load_file(img, src, err)) { std::printf("ERR cannot read the image %s\n", img.c_str()); std::fflush(stdout); continue; }
        if (!prepare_image(src, geo, o.min_tokens, o.max_tokens, prep, err)) { std::printf("ERR the image could not be preprocessed (%s)\n", err.c_str()); std::fflush(stdout); continue; }
        const int n_expect = (prep.w / geo.align()) * (prep.h / geo.align());
        // never silently produce many times the budget (I7, #3690): over the limit (a rounding margin of an eighth) the picture is refused
        if (o.max_tokens > 0 && n_expect > o.max_tokens + o.max_tokens / 8) {
            std::printf("ERR the picture became %d image tokens, over the limit of %d (vision.max_tokens); send a smaller picture or raise the limit\n", n_expect,
                        o.max_tokens);
            std::fflush(stdout);
            continue;
        }
        std::vector<float> rows;
        int nx = 0, ny = 0;
        if (std::getenv("STRATA_VIT_PROF"))
            std::fprintf(stderr, "vit-prof: read + decode + prepare %.2f ms\n", std::chrono::duration<double, std::milli>(clock::now() - t0).count());
        if (!encode(prep, rows, nx, ny, err)) { std::printf("ERR the vision encoder failed (%s)\n", err.c_str()); std::fflush(stdout); continue; }
        const int n = nx * ny;
        FILE* f = std::fopen(out.c_str(), "wb");
        if (!f) { std::printf("ERR cannot write %s\n", out.c_str()); std::fflush(stdout); continue; }
        const int32_t hdr[5] = {0x31455653, n, nx, ny, geo.out_dim};
        const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(rows.data(), sizeof(float) * (size_t) geo.out_dim, (size_t) n, f) == (size_t) n;
        std::fclose(f);
        if (!ok) { std::printf("ERR short write to %s\n", out.c_str()); std::fflush(stdout); continue; }
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        std::printf("OK %d %d %d %.0f\n", n, nx, ny, ms);
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace strata_vit
