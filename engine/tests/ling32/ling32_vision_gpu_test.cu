// tests/ling32/ling32_vision_gpu_test.cu - the GPU picture encoder against the float64 reference, against the CPU encoder, and its memory / idle-unload behaviour.
//
//   ling32_vision_gpu_test VISION.strata GOLDEN_DIR IMAGE_DIR [--tol 1e-4] [--device N] [--idle S] [--no-cpu] [stem ...]
#include "ling32_vision_gpu.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace strata::ling32;

static int g_fail = 0;
#define CHECK(cond, ...)                                             \
    do {                                                             \
        if (!(cond)) { std::printf("  FAIL: " __VA_ARGS__); std::printf("\n"); ++g_fail; } \
    } while (0)

template <class T>
static bool read_all(const std::string& path, std::vector<T>& v) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    v.resize(static_cast<size_t>(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    return static_cast<bool>(f);
}
static double rel_l2(const float* a, const double* b, size_t n, double* mx) {
    double num = 0, den = 0;
    *mx = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
        *mx = std::max(*mx, std::fabs(d));
    }
    return std::sqrt(num / std::max(den, 1e-300));
}
static double rel_ff(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        num += d * d;
        den += static_cast<double>(b[i]) * b[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}
static size_t free_mib() {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return f >> 20;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    if (argc < 4) { std::printf("usage: %s VISION.strata GOLDEN_DIR IMAGE_DIR [--tol T] [--device N] [--idle S] [--no-cpu] [stem...]\n", argv[0]); return 2; }
    const std::string vis = argv[1], gold = argv[2], imgs = argv[3];
    double tol = 1e-4, idle = 2.0;
    int device = 0;
    bool cpu = true;
    std::vector<std::string> stems;
    for (int i = 4; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--tol") && i + 1 < argc) tol = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--device") && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--idle") && i + 1 < argc) idle = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--no-cpu")) cpu = false;
        else stems.push_back(argv[i]);
    }
    if (stems.empty()) stems = {"tiny_100x60", "noise_250x370", "grad_300x500", "shapes_448", "doc_480x640"};
    cudaSetDevice(device);
    cudaFree(nullptr);
    std::printf("device %d: %.1f GiB total -> default backend '%s'; free %zu MiB at start\n", device, vision_gpu_total_bytes(device) / 1073741824.0, vision_default_backend(vision_gpu_total_bytes(device)), free_mib());
    VisionWeights W;
    std::string err;
    if (cpu && !W.load(vis, err)) { std::printf("load: %s\n", err.c_str()); return 1; }
    const size_t free0 = free_mib();
    VisionGpu G(vis, device, 0.0);   // idle unload tested separately below
    const VisionCfg C = cpu ? W.c : VisionCfg();
    for (const std::string& stem : stems) {
        std::printf("== %s\n", stem.c_str());
        PreparedImage im;
        if (!vision_prepare_file(C, imgs + "/" + stem + ".png", im, err)) { std::printf("  prepare: %s\n", err.c_str()); ++g_fail; continue; }
        std::vector<double> ref;
        if (!read_all(gold + "/" + stem + ".out.f64", ref)) { std::printf("  golden missing\n"); ++g_fail; continue; }
        std::vector<float> out, out2;
        VisionCheckpoints ck;
        VisionGpuStats st;
        if (!G.encode(im, out, err, &ck, &st)) { std::printf("  encode: %s\n", err.c_str()); ++g_fail; continue; }
        double mx = 0;
        const double rel = rel_l2(out.data(), ref.data(), std::min(out.size(), ref.size()), &mx);
        size_t bad = 0;
        for (float v : out) bad += !std::isfinite(v);
        std::vector<float> e_ref, b0, b13, b26;
        read_all(gold + "/" + stem + ".ck_embed.f32", e_ref);
        read_all(gold + "/" + stem + ".ck_blk0.f32", b0);
        read_all(gold + "/" + stem + ".ck_blk13.f32", b13);
        read_all(gold + "/" + stem + ".ck_blk26.f32", b26);
        std::printf("  gpu: %zu embeddings, encode %.1f ms (upload %.1f ms, weights %.0f MiB, scratch %.0f MiB); rel L2 vs float64: embed %.2e blk0 %.2e blk13 %.2e blk26 %.2e OUT %.2e (max abs %.2e)\n",
                    out.size() / static_cast<size_t>(C.out_dim), st.encode_ms, st.uploaded_now ? st.upload_ms : 0.0, st.weight_bytes / 1048576.0, st.scratch_bytes / 1048576.0, rel_ff(ck.embed, e_ref), rel_ff(ck.blk0, b0), rel_ff(ck.blk13, b13),
                    rel_ff(ck.blk26, b26), rel, mx);
        CHECK(bad == 0, "%zu NaN / Inf", bad);
        CHECK(out.size() == ref.size(), "output size %zu vs %zu", out.size(), ref.size());
        CHECK(rel <= tol, "relative error %.3e above %.1e", rel, tol);
        if (stem == "shapes_448") CHECK(out.size() == 196u * static_cast<size_t>(C.out_dim), "448x448 must give 196 embeddings");
        // run twice: bit-identical (no atomics, fixed order)
        VisionGpuStats st2;
        G.encode(im, out2, err, nullptr, &st2);
        CHECK(out == out2, "two runs of the same picture differ");
        if (cpu) {
            std::vector<float> oc;
            const double t0 = now();
            vision_encode_cpu(W, im, oc, err);
            const double dt = now() - t0;
            double mx2 = 0;
            std::vector<double> ocd(oc.begin(), oc.end());
            const double rc = rel_l2(out.data(), ocd.data(), std::min(out.size(), ocd.size()), &mx2);
            std::printf("  cpu %.2f s; gpu %.1f ms (second run %.1f ms); gpu vs cpu rel L2 %.2e (max abs %.2e)\n", dt, st.encode_ms, st2.encode_ms, rc, mx2);
        }
    }
    // memory / idle unload
    {
        const size_t held = free0 - free_mib();
        std::printf("== memory: device memory taken while loaded (weights + driver pools) %zu MiB; G.device_bytes() %.0f MiB\n", held, G.device_bytes() / 1048576.0);
        CHECK(G.loaded(), "weights should be resident");
        {   // the idle clock runs from the end of the last encode: do one now so that it starts when we start timing
            PreparedImage im0;
            std::vector<float> o0;
            vision_prepare_file(C, imgs + "/" + stems.front() + ".png", im0, err);
            G.encode(im0, o0, err);
        }
        G.set_idle_seconds(idle);
        const double t0 = now();
        while (G.loaded() && now() - t0 < idle + 10) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const double dt = now() - t0;
        std::printf("   idle unload after %.1f s (configured %.1f s); unload count %d; free %zu MiB (started %zu MiB)\n", dt, idle, G.unload_count(), free_mib(), free0);
        CHECK(!G.loaded() && G.unload_count() == 1 && dt >= idle - 0.2 && dt < idle + 3, "idle unload did not happen on time");
        CHECK(free_mib() + 64 >= free0, "device memory not returned: free %zu MiB vs %zu MiB at start", free_mib(), free0);
        // reload after unload
        PreparedImage im;
        std::vector<float> out;
        VisionGpuStats st;
        vision_prepare_file(C, imgs + "/" + stems.back() + ".png", im, err);
        CHECK(G.encode(im, out, err, nullptr, &st) && st.uploaded_now, "encode after unload must reload the weights (%s)", err.c_str());
        std::printf("   reload after unload: upload %.0f ms, encode %.1f ms\n", st.upload_ms, st.encode_ms);
        G.unload();
        CHECK(!G.loaded() && free_mib() + 64 >= free0, "explicit unload");
    }
    std::printf("%s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
