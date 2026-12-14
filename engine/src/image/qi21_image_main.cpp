// src/image/qi21_image_main.cpp - test program strata-image (step 5; not shipped, not called by the server, in no build
// that ships): prompt + size + seed -> PNG with Strata's own parts only, no stable-diffusion.cpp and no ggml in the
// process.  sd-cli stays the default and the fallback everywhere.
//
//   strata-image --te <Qwen3-VL text encoder .gguf> --dit <qwen-image-2.1 DiT .gguf> --vae <VAE .safetensors>
//                --prompt TEXT -o OUT.png [--width 1024] [--height 1024] [--seed 42] [--steps 8]
//                [--dump DIR] [--report FILE.json] [--threads N] [--plan auto|resident|te-released]
//                [--te-mode auto|resident|streamed] [--dit-mode auto|resident|streamed]
//
// The pipeline, part by part (each a tested piece of its own):
//   tokens      Qwen2Tok + qwen_image_tokens (src/image/te/qwen2_tok.cpp; ids identical to sd.cpp's)
//   condition   qwen3vl_te_encode (src/image/te/qwen3vl_te.cu) + qi21_condition (token weights, system rows dropped)
//   noise       qi21_noise (Philox, the x86 stream sd.cpp computes on a PC) -> qi21_initial_latent at sigma 1
//   8 steps     Turbo's sigmas (qi21_parse_sigmas(QI21_TURBO_SIGMAS)); per step qi21_dit_step at t = sigma x 1000
//               (src/image/dit/qi21_dit.cu), then qi21_euler_step (sd.cpp's bytes given the same velocity)
//   decode      wan_vae_denormalize + wan_vae_decode (src/image/vae/wan_vae.cu, row bands) + qi21_picture_to_unit
//   PNG         qi21_picture_to_u8 + png_write_file (stored deflate blocks, the "parameters" text chunk)
//
// Memory, decided by the card's TOTAL memory (never its free memory), as the STEP 5 DESIGN note plans it:
//   24 GB and up   "resident": the text encoder, the DiT and the VAE opened at the start and kept to the end;
//   under 24 GB    "te-released": the text encoder opened, used and closed before the DiT and the VAE are opened
//                  (under 14 GiB the text encoder itself streams its layers, its own auto mode).
// --plan resident / te-released forces one plan (a measurement switch for the memory rows of smaller cards on a big
// one; the pictures do not depend on it); --te-mode the text encoder's own mode (streamed = the under-14-GiB layout).
// Only the GB10 row and the plans forced on one card are measured so far.
//
// Prints one line per stage (open, encode, steps, decode, png): wall time, the stage's own GPU time where a part
// measures it, the parts' own device memory at the stage's end (each live part's peak so far), the device memory in
// use as the driver reports it (sampled every 2 ms during the stage, largest value minus the value before the first
// open), and the process's host peak (ru_maxrss).  --report writes the same as JSON.  --dump writes the stage tensors
// with the names tools/image/gate/stage_hooks.py uses (tokens, cond, noise, dit_x_k, dit_t_k, vel_k, latent, vae_in,
// vae_out; float32 / int32 with a .shape file) for the checks against sd.cpp's dumps.
//
// Build (CUDA; the noise table from `python tools/image/sdcpp_noise/apply.py --prepare NOISEINC`):
//   nvcc -O3 -std=c++17 -arch=native -Iinclude -Isrc/image/te -Isrc/image/vae -Itools/image/sdcpp_noise -INOISEINC
//        -Xcompiler -ffp-contract=off src/image/qi21_image_main.cpp src/image/pipeline/qi21_glue.cpp
//        src/image/te/qwen2_tok.cpp src/image/te/qwen3vl_te.cu src/image/te/te_dequant.cu src/image/te/te_dequant_host.cpp
//        src/image/dit/qi21_dit.cu src/image/dit/qi21_kernels.cu src/image/dit/dit_gemm.cu src/image/dit/qi21_rope.cpp
//        src/image/vae/wan_vae.cu src/image/vae/qi21_pixels.cpp src/image/noise/qi21_noise.cpp
//        src/image/sample/qi21_sampler.cpp src/image/png/png_write.cpp -lcublas -o strata-image
// HIP: written against include/strata/hip_compat like the parts; not compiled yet (owed, p620).
#include "strata/image/png_write.hpp"
#include "strata/image/qi21_dit.hpp"
#include "strata/image/qi21_image.hpp"
#include "strata/image/qi21_noise.hpp"
#include "strata/image/qi21_pixels.hpp"
#include "strata/image/qi21_sampler.hpp"
#include "strata/image/qwen2_tok.hpp"
#include "strata/image/qwen3vl_te.hpp"
#include "strata/image/wan_vae.hpp"

#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include "strata/hip_compat/cuda_runtime.h"
#else
#include <cuda_runtime.h>
#endif

#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#else
#include <sys/resource.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::image;

namespace {

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

// ---- condition cache: prompt + TE file -> the condition rows, so a repeated prompt skips the text encoder.
// Key = TE absolute path + size + mtime + te-mode + cfg flag + prompt + negative; a hit short-circuits TE open.
struct CondCache {
    int C = 0, L = 0, L0 = 0;
    std::vector<float> cond, cond0;
};

uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

std::string cond_cache_key(const std::string& te_path, const std::string& prompt, const std::string& negative, int te_mode,
                           bool cfg) {
    std::error_code ec;
    const auto size = (long long) fs::file_size(te_path, ec);
    const auto mt = (long long) fs::last_write_time(te_path, ec).time_since_epoch().count();
    std::string s = "strata-cond-v1|";
    s += fs::absolute(te_path, ec).lexically_normal().string();
    s += "|" + std::to_string(size) + "|" + std::to_string(mt) + "|te" + std::to_string(te_mode) + "|" +
         (cfg ? "cfg" : "nocfg");
    s += "|" + prompt + "\x1f" + negative;
    char b[17];
    std::snprintf(b, sizeof b, "%016llx", (unsigned long long) fnv1a64(s));
    return b;
}

bool cond_cache_load(const fs::path& p, CondCache* c) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return false;
    char magic[8];
    uint32_t ver = 0, C = 0, L = 0, L0 = 0, rsv = 0;
    in.read(magic, 8);
    if (!in || std::memcmp(magic, "STRCOND1", 8) != 0) return false;
    in.read(reinterpret_cast<char*>(&ver), 4);
    in.read(reinterpret_cast<char*>(&C), 4);
    in.read(reinterpret_cast<char*>(&L), 4);
    in.read(reinterpret_cast<char*>(&L0), 4);
    in.read(reinterpret_cast<char*>(&rsv), 4);
    if (!in || ver != 1 || C == 0 || L == 0 || L > 100000 || L0 > 100000) return false;
    c->C = (int) C;
    c->L = (int) L;
    c->L0 = (int) L0;
    c->cond.assign((size_t) C * L, 0.0f);
    c->cond0.assign((size_t) C * L0, 0.0f);
    in.read(reinterpret_cast<char*>(c->cond.data()), (std::streamsize) c->cond.size() * 4);
    in.read(reinterpret_cast<char*>(c->cond0.data()), (std::streamsize) c->cond0.size() * 4);
    return (bool) in && in.peek() == std::char_traits<char>::eof();
}

bool cond_cache_save(const fs::path& p, const CondCache& c) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    const fs::path tmp = fs::path(p.string() + ".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        const uint32_t ver = 1, C = (uint32_t) c.C, L = (uint32_t) c.L, L0 = (uint32_t) c.L0, rsv = 0;
        out.write("STRCOND1", 8);
        out.write(reinterpret_cast<const char*>(&ver), 4);
        out.write(reinterpret_cast<const char*>(&C), 4);
        out.write(reinterpret_cast<const char*>(&L), 4);
        out.write(reinterpret_cast<const char*>(&L0), 4);
        out.write(reinterpret_cast<const char*>(&rsv), 4);
        out.write(reinterpret_cast<const char*>(c.cond.data()), (std::streamsize) c.cond.size() * 4);
        out.write(reinterpret_cast<const char*>(c.cond0.data()), (std::streamsize) c.cond0.size() * 4);
        if (!out) return false;
    }
    fs::remove(p, ec);
    fs::rename(tmp, p, ec);
    return !ec;
}

double host_peak_gb() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX c{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&c), sizeof c)) return 0.0;
    return (double) c.PeakWorkingSetSize / 1e9;
#else
    struct rusage ru {};
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss * 1024.0 / 1e9;   // Linux: KiB
#endif
}

// The driver's view of device memory in use (total - free), sampled on a thread; reset() starts a new stage.
class MemSampler {
public:
    MemSampler() {
        size_t f = 0, t = 0;
        cudaMemGetInfo(&f, &t);
        base_ = t - f;
        total_ = t;
        stage_max_ = base_;
        th_ = std::thread([this] {
            while (!stop_) {
                sample();
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
    }
    ~MemSampler() {
        stop_ = true;
        th_.join();
    }
    void sample() {
        size_t f = 0, t = 0;
        if (cudaMemGetInfo(&f, &t) != cudaSuccess) return;
        std::lock_guard<std::mutex> g(mu_);
        stage_max_ = std::max(stage_max_, t - f);
    }
    // the stage's largest value above the start, then a new stage
    double take_stage_gb() {
        sample();
        std::lock_guard<std::mutex> g(mu_);
        const double r = stage_max_ > base_ ? (stage_max_ - base_) / 1e9 : 0.0;
        size_t f = 0, t = 0;
        cudaMemGetInfo(&f, &t);
        stage_max_ = t - f;
        return r;
    }
    size_t total() const { return total_; }

private:
    size_t base_ = 0, total_ = 0, stage_max_ = 0;
    std::mutex mu_;
    std::atomic<bool> stop_{false};
    std::thread th_;
};

struct Stage {
    std::string name;
    double wall_ms = 0, gpu_ms = -1;
    double ours_gb = 0, driver_gb = 0, host_gb = 0;
    std::string note;
};

bool write_bin(const fs::path& p, const void* data, size_t bytes) {
    std::ofstream f(p, std::ios::binary);
    f.write(static_cast<const char*>(data), (std::streamsize) bytes);
    return (bool) f;
}

void dump_f32(const fs::path& dir, const std::string& name, const std::vector<float>& v, const std::string& shape) {
    if (dir.empty()) return;
    write_bin(dir / (name + ".bin"), v.data(), v.size() * 4);
    std::ofstream(dir / (name + ".shape")) << shape << "\n";
}

std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\', o += c;
        else if (c == '\n') o += "\\n";
        else if ((unsigned char) c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", c);
            o += b;
        } else o += c;
    }
    return o;
}

int usage() {
    std::fprintf(stderr,
                 "usage: strata-image --te TE.gguf --dit DIT.gguf --vae VAE.safetensors --prompt TEXT -o OUT.png\n"
                 "                    [--width 1024] [--height 1024] [--seed 42] [--steps 8] [--dump DIR] [--report FILE]\n"
                 "                    [--threads N] [--plan auto|resident|te-released] [--te-mode auto|resident|streamed]\n"
                 "                    [--dit-mode auto|resident|streamed] [--prompt-file FILE (instead of --prompt)]\n"
                 "                    [--cond-cache DIR (skip the text encoder on a repeated prompt+TE)]\n"
                 "                    [--warm (read the TE/DiT/VAE files into the page cache and exit)]\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string te_path, dit_path, vae_path, prompt, out_png, dump_dir, report_path, plan_arg = "auto";
    int width = 1024, height = 1024, steps = 8, threads = 8, te_mode = 0, dit_mode = 0, frames = 1;
    std::string sigmas_arg, cond_cache_arg;
    double cfg_scale = 1.0;
    std::string negative;
    uint64_t seed = 42;
    bool have_prompt = false, warm_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (a == "--te" && (v = next())) te_path = v;
        else if (a == "--dit" && (v = next())) dit_path = v;
        else if (a == "--vae" && (v = next())) vae_path = v;
        else if (a == "--prompt" && (v = next())) prompt = v, have_prompt = true;
        else if (a == "--prompt-file" && (v = next())) {              // not on the command line: ps can read argv
            std::ifstream in(v, std::ios::binary);
            if (!in) return usage();
            std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (!s.empty() && s.back() == '\n') s.pop_back();
            prompt = s;
            have_prompt = true;
        }
        else if ((a == "-o" || a == "--output") && (v = next())) out_png = v;
        else if (a == "--width" && (v = next())) width = std::atoi(v);
        else if (a == "--height" && (v = next())) height = std::atoi(v);
        else if (a == "--seed" && (v = next())) seed = std::strtoull(v, nullptr, 10);
        else if (a == "--steps" && (v = next())) steps = std::atoi(v);
        else if (a == "--frames" && (v = next())) frames = std::atoi(v);
        else if (a == "--dump" && (v = next())) dump_dir = v;
        else if (a == "--report" && (v = next())) report_path = v;
        else if (a == "--threads" && (v = next())) threads = std::max(1, std::atoi(v));
        else if (a == "--plan" && (v = next())) plan_arg = v;
        else if (a == "--te-mode" && (v = next()))
            te_mode = !std::strcmp(v, "resident") ? 1 : !std::strcmp(v, "streamed") ? 2 : !std::strcmp(v, "auto") ? 0 : -1;
        else if (a == "--dit-mode" && (v = next()))
            dit_mode = !std::strcmp(v, "resident") ? 1 : !std::strcmp(v, "streamed") ? 2 : !std::strcmp(v, "auto") ? 0 : -1;
        else if (a == "--sigmas" && (v = next())) sigmas_arg = v;
        else if (a == "--cfg-scale" && (v = next())) cfg_scale = std::atof(v);
        else if (a == "--negative" && (v = next())) negative = v;
        else if (a == "--cond-cache" && (v = next())) cond_cache_arg = v;
        else if (a == "--warm") warm_only = true;
        else return usage();
    }
    if (warm_only) {                                  // IMG-WARM: page the weights in before the first request
        std::vector<char> buf(8u << 20);
        for (const std::string* pth : {&te_path, &dit_path, &vae_path}) {
            if (pth->empty()) continue;
            std::ifstream in(*pth, std::ios::binary);
            if (!in) {
                std::fprintf(stderr, "strata-image: warm: cannot open %s\n", pth->c_str());
                return 1;
            }
            size_t total = 0;
            while (in.read(buf.data(), (std::streamsize) buf.size()) || in.gcount() > 0) total += (size_t) in.gcount();
            std::printf("warm %s: %zu bytes\n", pth->c_str(), total);
        }
        std::printf("STRATA-IMAGE WARM OK\n");
        return 0;
    }
    if (frames < 1) return usage();
    if (te_path.empty() || dit_path.empty() || vae_path.empty() || !have_prompt || out_png.empty()) return usage();
    if (steps < 1 || steps > 100) {
        std::fprintf(stderr, "strata-image: --steps must be 1..100\n");
        return 2;
    }
    if (width < 16 || height < 16 || width % 16 || height % 16) {
        std::fprintf(stderr, "strata-image: width and height must be multiples of 16 (got %dx%d)\n", width, height);
        return 2;
    }
    // sigmas: the caller's, else Turbo's own for its 8 steps, else uniform flow-match 1 - i/steps
    std::vector<float> sigmas;
    std::string sigmas_mode;
    if (sigmas_arg == "dynamic") {
        // FlowMatchEulerDiscreteScheduler, use_dynamic_shifting (Viggle/Qwen-Image-2.1): mu from the latent's
        // token count (base 256 -> 8192, shift 0.5 -> 0.9), sigma' = shift*s / (1 + (shift-1)*s)
        for (int i = 0; i <= steps; ++i) sigmas.push_back(1.0f - (float) i / (float) steps);
        const double seq = (double) (width / 16) * (double) (height / 16);
        const double mu = (0.9 - 0.5) * (seq - 256.0) / (8192.0 - 256.0) + 0.5;
        const double shift = std::exp(mu);
        for (float& sg : sigmas) sg = (float) (shift * sg / (1.0 + (shift - 1.0) * sg));
        sigmas_mode = "dynamic";
        std::fprintf(stderr, "strata-image: %d steps, dynamic-shift sigmas (shift %.3f for %dx%d)\n", steps, shift,
                     width, height);
    } else if (!sigmas_arg.empty()) {
        sigmas = qi21_parse_sigmas(sigmas_arg);
        sigmas_mode = "custom";
    } else if (steps == 8) {
        sigmas = qi21_parse_sigmas(QI21_TURBO_SIGMAS);
        sigmas_mode = "turbo";
    } else {
        for (int i = 0; i <= steps; ++i) sigmas.push_back(1.0f - (float) i / (float) steps);
        sigmas_mode = "uniform";
        std::fprintf(stderr, "strata-image: %d steps, uniform flow-match sigmas (give --sigmas for another schedule)\n",
                     steps);
    }
    if ((int) sigmas.size() != steps + 1) {
        std::fprintf(stderr, "strata-image: the schedule has %zu sigmas for %d steps (need %d)\n", sigmas.size(), steps,
                     steps + 1);
        return 2;
    }
    const fs::path dump(dump_dir);
    if (!dump.empty()) fs::create_directories(dump);
    const int lw = width / 16, lh = height / 16;   // the latent: [64][lh][lw]

    std::vector<Stage> stages;
    std::string cache_dir = cond_cache_arg;
    if (cache_dir.empty()) {
        if (const char* e = std::getenv("STRATA_IMAGE_COND_CACHE")) cache_dir = e;
    }
    std::string cache_key;
    bool cache_hit = false;
    CondCache cc;
    if (!cache_dir.empty()) {
        cache_key = cond_cache_key(te_path, prompt, negative, te_mode, cfg_scale != 1.0);
        cache_hit = cond_cache_load(fs::path(cache_dir) / (cache_key + ".cond"), &cc);
    }

    MemSampler mem;
    const size_t total = mem.total();
    if ((plan_arg != "auto" && plan_arg != "resident" && plan_arg != "te-released") || te_mode < 0 || dit_mode < 0)
        return usage();
    const int dit_flags = dit_mode == 1 ? QI21_DIT_RESIDENT : dit_mode == 2 ? QI21_DIT_STREAMED : 0;
    const bool resident = plan_arg == "auto" ? total >= (size_t) 24 * 1000 * 1000 * 1000 : plan_arg == "resident";
    const char* plan = resident ? "resident" : "te-released";
    std::printf("strata-image: %dx%d, seed %llu, %d steps; device memory %.1f GB total -> plan %s%s\n", width, height,
                (unsigned long long) seed, steps, total / 1e9, plan, plan_arg == "auto" ? "" : " (forced by --plan)");

    std::string err;
    Qwen3VlTe* te = nullptr;
    Qi21Dit* dit = nullptr;
    WanVae* vae = nullptr;
    Qwen3VlTeStats te_st;
    Qi21DitStats dit_st;
    WanVaeStats vae_st;
    bool te_live = false, dit_live = false, vae_live = false;
    auto ours_gb = [&]() {
        double s = 0;
        if (te_live) s += te_st.peak_bytes;
        if (dit_live) s += dit_st.peak_bytes;
        if (vae_live) s += vae_st.peak_bytes;
        return s / 1e9;
    };
    auto fail = [&](const std::string& what) {
        std::fprintf(stderr, "strata-image: %s\n", what.c_str());
        if (te) qwen3vl_te_close(te);
        if (dit) qi21_dit_close(dit);
        if (vae) wan_vae_close(vae);
        std::printf("STRATA-IMAGE FAIL\n");
        return 1;
    };
    double open_ms = 0;
    std::string open_note;
    auto open_dit_vae = [&]() -> bool {
        auto t0 = clk::now();
        dit = qi21_dit_open(dit_path, -1, &err, dit_flags);
        if (!dit) return false;
        dit_live = true;
        vae = wan_vae_open(vae_path, -1, &err, threads);
        if (!vae) return false;
        vae_live = true;
        wan_vae_set_streaming(vae, true);
        open_ms += ms_since(t0);
        open_note += "dit: " + qi21_dit_open_report(dit) + "; vae: " + wan_vae_open_report(vae) + "; ";
        return true;
    };

    // ---- open
    auto t_open = clk::now();
    std::unique_ptr<Qwen2Tok> tok;
    QwenImageTokens toks;
    int C = cc.C, L = cc.L, L0 = cc.L0;
    std::vector<float> cond = std::move(cc.cond), cond0 = std::move(cc.cond0);
    if (!cache_hit) {
        tok = Qwen2Tok::from_gguf(te_path, &err);
        if (!tok) return fail("tokenizer: " + err);
        te = qwen3vl_te_open(te_path, -1, &err, te_mode, threads);
        if (!te) return fail("text encoder: " + err);
        te_live = true;
        open_ms += ms_since(t_open);
        open_note += "te: " + qwen3vl_te_open_report(te) + "; ";
    } else {
        open_note += "te: condition cache hit, " + cache_key + "; ";
    }
    if (resident && !open_dit_vae()) return fail("open: " + err);
    stages.push_back({"open", open_ms, -1, 0, mem.take_stage_gb(), host_peak_gb(), open_note});

    // ---- encode
    auto t_enc = clk::now();
    if (!cache_hit) {
        err = qwen_image_tokens(*tok, prompt, &toks);
        if (!err.empty()) return fail("tokens: " + err);
        const int n = (int) toks.ids.size();
        C = qwen3vl_te_hidden(te);
        std::vector<float> hidden((size_t) n * C);
        err = qwen3vl_te_encode(te, toks.ids.data(), n, hidden.data(), &te_st);
        if (!err.empty()) return fail("encode: " + err);
        cond = qi21_condition(std::move(hidden), n, C, toks.weights, toks.n_system);
        L = n - toks.n_system;
        // CFG: the empty negative's condition rows, encoded while the text encoder is still open
        if (cfg_scale != 1.0) {
            QwenImageTokens t0;
            err = qwen_image_tokens(*tok, negative, &t0);
            if (!err.empty()) return fail("negative: " + err);
            std::vector<float> h0((size_t) t0.ids.size() * C);
            err = qwen3vl_te_encode(te, t0.ids.data(), (int) t0.ids.size(), h0.data());
            if (!err.empty()) return fail("negative encode: " + err);
            cond0 = qi21_condition(std::move(h0), (int) t0.ids.size(), C, t0.weights, t0.n_system);
            L0 = (int) t0.ids.size() - t0.n_system;
            if (L0 <= 0) return fail("the empty negative has no condition rows for CFG");
        }
        if (!cache_dir.empty()) {
            CondCache out{C, L, L0, cond, cond0};
            if (!cond_cache_save(fs::path(cache_dir) / (cache_key + ".cond"), out))
                std::fprintf(stderr, "strata-image: condition cache: cannot write %s\n", cache_dir.c_str());
        }
    }
    stages.push_back({"encode", ms_since(t_enc), cache_hit ? -1 : te_st.encode_ms, ours_gb(), mem.take_stage_gb(),
                      host_peak_gb(),
                      cache_hit ? "cond cache hit, " + std::to_string(L) + " condition rows"
                                : std::to_string((int) toks.ids.size()) + " tokens, " + std::to_string(L) +
                                      " condition rows" + (te_st.streamed ? ", streamed" : ", resident")});
    if (!dump.empty()) {
        if (!cache_hit) {
            write_bin(dump / "tokens.bin", toks.ids.data(), toks.ids.size() * 4);
            std::ofstream(dump / "tokens.start") << toks.n_system << "\n";
        }
        dump_f32(dump, "cond", cond, std::to_string(C) + " " + std::to_string(L));
    }
    if (!resident) {
        auto t0 = clk::now();
        qwen3vl_te_close(te);
        te = nullptr;
        te_live = false;
        open_ms = 0;
        open_note.clear();
        if (!open_dit_vae()) return fail("open: " + err);
        stages[0].wall_ms += ms_since(t0);
        stages[0].note += open_note;
    }

    // ---- frames: one open/encode, then N seeds (--frames N; -o is a directory then)
    const int nframes = std::max(1, std::min(1024, frames));
    fs::path out_path(out_png);
    if (nframes > 1) {
        std::error_code ec;
        fs::create_directories(out_path, ec);
        if (ec) return fail("frames: cannot create " + out_png);
    }
    const size_t nl = (size_t) 64 * lh * lw;
    if (qi21_dit_in_channels(dit) != 64 || qi21_dit_out_channels(dit) != 64 || qi21_dit_context_dim(dit) != C)
        return fail("the DiT's channels do not match a 64-channel latent and the text encoder's width");
    const std::string lshape = std::to_string(lw) + " " + std::to_string(lh) + " 64 1";
    const int W = 16 * lw, H = 16 * lh, PC = 4;
    for (int f = 0; f < nframes; ++f) {
        const uint64_t fseed = seed + (uint64_t) f;
        // ---- steps
        auto t_steps = clk::now();
        const std::vector<float> noise = qi21_noise(fseed, (uint32_t) nl);
        if (f == 0) dump_f32(dump, "noise", noise, lshape);
        std::vector<float> x = qi21_initial_latent(noise, sigmas[0]), vel(nl), vel_u;
        if (cfg_scale != 1.0) vel_u.assign(nl, 0.0f);
        double dit_gpu_ms = 0;
        std::string step_ms;
        for (int k = 0; k < steps; ++k) {
            const float t = qi21_timestep(sigmas[(size_t) k]);
            if (f == 0) {
                dump_f32(dump, "dit_x_" + std::to_string(k), x, lshape);
                dump_f32(dump, "dit_t_" + std::to_string(k), std::vector<float>{t}, "1");
            }
            Qi21DitStats st;
            if (cfg_scale != 1.0) {                        // CFG: the empty negative, its own prefix slot
                err = qi21_dit_step_slot(dit, x.data(), lw, lh, cond0.data(), L0, t, vel_u.data(), &st, 1);
                if (!err.empty()) return fail("uncond step " + std::to_string(k) + ": " + err);
            }
            err = qi21_dit_step_slot(dit, x.data(), lw, lh, cond.data(), L, t, vel.data(), &st, 0);
            if (!err.empty()) return fail("step " + std::to_string(k) + ": " + err);
            if (cfg_scale != 1.0)
                for (size_t i = 0; i < nl; ++i) vel[i] = vel_u[i] + (float) cfg_scale * (vel[i] - vel_u[i]);
            dit_st.peak_bytes = std::max(dit_st.peak_bytes, st.peak_bytes);
            dit_st.weight_bytes = st.weight_bytes;
            dit_st.streamed = st.streamed;
            dit_st.slots = st.slots;
            dit_st.blocks_copied = st.blocks_copied;
            dit_st.bytes_copied = st.bytes_copied;
            dit_st.full_weight_bytes = st.full_weight_bytes;
            dit_gpu_ms += st.step_ms;
            step_ms += (k ? " " : "") + std::to_string((int) (st.step_ms + 0.5));
            if (f == 0) dump_f32(dump, "vel_" + std::to_string(k), vel, lshape);
            qi21_euler_step(x.data(), vel.data(), nl, sigmas[(size_t) k], sigmas[(size_t) k + 1]);
        }
        if (f == 0) dump_f32(dump, "latent", x, lshape);
        stages.push_back({"steps", ms_since(t_steps), dit_gpu_ms, ours_gb(), mem.take_stage_gb(), host_peak_gb(),
                          "per step ms: " + step_ms +
                              (dit_st.streamed ? ", dit streamed (" + std::to_string(dit_st.slots) + " slots, " +
                                                    std::to_string(dit_st.bytes_copied >> 20) + " MB copied)"
                                              : ", dit resident") +
                              (nframes > 1 ? ", frame " + std::to_string(f) + " seed " + std::to_string(fseed) : "")});

        // ---- decode
        auto t_dec = clk::now();
        wan_vae_denormalize(x.data(), lh, lw);
        if (f == 0) dump_f32(dump, "vae_in", x, lshape);
        std::vector<float> pic((size_t) PC * W * H);
        err = wan_vae_decode(vae, x.data(), lh, lw, pic.data(), &vae_st);
        if (!err.empty()) return fail("decode: " + err);
        qi21_picture_to_unit(pic.data(), pic.size());
        if (f == 0) dump_f32(dump, "vae_out", pic, std::to_string(W) + " " + std::to_string(H) + " " + std::to_string(PC) + " 1");
        stages.push_back({"decode", ms_since(t_dec), vae_st.decode_ms, ours_gb(), mem.take_stage_gb(), host_peak_gb(), ""});

        // ---- PNG
        auto t_png = clk::now();
        std::vector<uint8_t> px((size_t) W * H * PC);
        qi21_picture_to_u8(pic.data(), W, H, PC, px.data());
        char fname[32];
        std::snprintf(fname, sizeof fname, "frame_%03d.png", f);
        const fs::path png_path = nframes > 1 ? out_path / fname : out_path;
        err = png_write_file(png_path.string(), px.data(), W, H, PC,
                             qi21_parameters_text(prompt, steps, fseed, width, height, fs::path(dit_path).filename().string()));
        if (!err.empty()) return fail("png: " + err);
        stages.push_back({"png", ms_since(t_png), -1, ours_gb(), mem.take_stage_gb(), host_peak_gb(), png_path.string()});
    }

    double total_ms = 0;
    for (const Stage& s : stages) {
        total_ms += s.wall_ms;
        std::printf("stage %-6s %9.1f ms", s.name.c_str(), s.wall_ms);
        if (s.gpu_ms >= 0) std::printf(" (gpu %.1f ms)", s.gpu_ms);
        std::printf(" | parts' own device memory %.3f GB | driver in use %.3f GB | host peak %.3f GB | %s\n",
                    s.ours_gb, s.driver_gb, s.host_gb, s.note.c_str());
    }
    std::printf("total %.1f ms; text encoder weights %.3f GB%s, DiT weights %.3f GB (%s), VAE weights %.3f GB\n", total_ms,
                te_st.weight_bytes / 1e9, cache_hit ? " (cond cache hit)" : "", dit_st.weight_bytes / 1e9,
                dit_st.streamed ? "streamed" : "resident", vae_st.weight_bytes / 1e9);
    if (!report_path.empty()) {
        std::ofstream r(report_path);
        r << "{\"width\": " << width << ", \"height\": " << height << ", \"seed\": " << seed << ", \"steps\": " << steps
          << ", \"plan\": \"" << plan << "\", \"device_total_gb\": " << total / 1e9 << ", \"total_ms\": " << total_ms
          << ", \"cond_cache_hit\": " << (cache_hit ? "true" : "false") << ", \"cond_cache_key\": \""
          << (cache_hit ? json_escape(cache_key) : std::string()) << "\""
          << ", \"te_weight_gb\": " << te_st.weight_bytes / 1e9 << ", \"dit_weight_gb\": " << dit_st.weight_bytes / 1e9
          << ", \"vae_weight_gb\": " << vae_st.weight_bytes / 1e9
          << ", \"dit_streamed\": " << (dit_st.streamed ? "true" : "false") << ", \"dit_slots\": " << dit_st.slots
          << ", \"dit_blocks_copied\": " << dit_st.blocks_copied << ", \"dit_bytes_copied\": " << dit_st.bytes_copied
          << ", \"dit_full_weight_gb\": " << dit_st.full_weight_bytes / 1e9
          << ", \"steps\": " << steps << ", \"frames\": " << nframes << ", \"sigmas_mode\": \"" << sigmas_mode << "\", \"cfg_scale\": " << cfg_scale
          << ", \"stages\": [";
        for (size_t i = 0; i < stages.size(); ++i) {
            const Stage& s = stages[i];
            r << (i ? ", " : "") << "{\"name\": \"" << s.name << "\", \"wall_ms\": " << s.wall_ms << ", \"gpu_ms\": "
              << s.gpu_ms << ", \"ours_gb\": " << s.ours_gb << ", \"driver_gb\": " << s.driver_gb << ", \"host_gb\": "
              << s.host_gb << ", \"note\": \"" << json_escape(s.note) << "\"}";
        }
        r << "]}\n";
    }
    if (te) qwen3vl_te_close(te);
    qi21_dit_close(dit);
    wan_vae_close(vae);
    std::printf("STRATA-IMAGE PASS %s\n", out_png.c_str());
    return 0;
}
