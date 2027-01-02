// src/ling32/ling32_vision_run.hpp - the runner's side of picture input (CUDA build): picks the encoder (GPU at 24 GB of VRAM or more, CPU below, or by flag), encodes the pictures of a prompt,
// expands the placeholders, builds the M-RoPE positions, and prefills the prompt through Ling32Engine::forward_mm in chunks.  Header only (included by ling32_main.cpp).
#pragma once

#include "ling32_engine.hpp"
#include "ling32_vision_gpu.hpp"
#include "strata/ling32/ling32_vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace strata::ling32 {

class VisionRun {
public:
    explicit VisionRun(const VisionRunOpts& o) : o_(o) {}
    const VisionCfg& cfg() const { return cfg_; }
    // "cpu" or "gpu": the backend that encode() uses
    std::string backend() const { return backend_; }
    VisionGpu* gpu() { return gpu_.get(); }
    const VisionGpuStats& gpu_stats() const { return gpu_stats_; }   // of the last GPU encode

    // Elastic VRAM lend hooks (ALL-GPU 0 MiB idle VRAM + 0% decode regression): release_fn shrinks expert pool
    // before GPU ViT upload, grow_fn restores experts immediately after GPU ViT unloads; all_res_fn enables Warm-Keep
    // ONLY when 100% of experts fit with >= ViT + 1 GiB free VRAM.
    void set_lender(std::function<size_t(size_t)> release_fn, std::function<size_t()> grow_fn,
                    std::function<bool()> all_res_fn = nullptr) {
        release_fn_ = std::move(release_fn);
        grow_fn_ = std::move(grow_fn);
        all_res_fn_ = std::move(all_res_fn);
    }

    bool init(std::string& err) {
        if (o_.file.empty()) { err = "pictures need --vision FILE (Ling-3.2-Air-Vision.strata)"; return false; }
        backend_ = o_.backend;
        if (backend_ == "auto") backend_ = vision_default_backend(vision_gpu_total_bytes(o_.device));
        if (backend_ != "cpu" && backend_ != "gpu") { err = "--vision-device must be auto, cpu or gpu"; return false; }
        if (backend_ == "cpu") {
            cpu_.reset(new VisionWeights);
            if (!cpu_->load(o_.file, err)) return false;
            cfg_ = cpu_->c;
        } else {
            VisionWeights probe;   // config only: the GPU object loads the weights itself on the first picture (and again after an idle unload)
            if (!probe.load(o_.file, err)) return false;
            cfg_ = probe.c;
            gpu_.reset(new VisionGpu(o_.file, o_.device, o_.idle_s));
            gpu_->set_on_unload([] { std::fprintf(stderr, "[vision] picture encoder idle: weights freed from the GPU\n"); });
        }
        return true;
    }

    bool encode(const PreparedImage& im, std::vector<float>& out, std::string& err, double* ms = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        bool ok;
        if (cpu_) {
            ok = vision_encode_cpu(*cpu_, im, out, err, o_.threads);
        } else {
            size_t released = 0;
            constexpr size_t kVitNeedBytes = 1280ull << 20;   // ~830 MiB weights + activations + margin
            if (!gpu_->loaded() && release_fn_) {
                size_t fb = 0, tb = 0;
#if !defined(STRATA_USE_SYCL)
                if (cudaSetDevice(o_.device) == cudaSuccess && cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                    if (fb < kVitNeedBytes) released = release_fn_(kVitNeedBytes - fb);
                }
#else
                released = release_fn_(kVitNeedBytes);
#endif
            }
            std::string gerr;
            ok = gpu_->encode(im, out, gerr, nullptr, &gpu_stats_);
            // Immediate post-encode VRAM reclaim + expert refill whenever experts had to shrink OR partial-VRAM card
            // (0 MiB idle VRAM, 0% decode regression). Warm-Keep ONLY when all experts fit with >= ViT + 1 GiB free.
            bool warm_keep = false;
            if (ok && released == 0 && all_res_fn_ && all_res_fn_()) {
#if !defined(STRATA_USE_SYCL)
                size_t fb = 0, tb = 0;
                if (cudaSetDevice(o_.device) == cudaSuccess && cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                    warm_keep = fb >= gpu_->device_bytes() + (1ull << 30);
                }
#else
                warm_keep = false;
#endif
            }
            if (!ok || !warm_keep) {
                if (gpu_->loaded()) gpu_->unload();
                if (released > 0 && grow_fn_) (void) grow_fn_();
            }
            if (!ok) {   // the GPU encoder refuses a picture that does not fit in the free device memory (or fails): this picture goes to the CPU encoder, the next one tries the GPU again
                std::fprintf(stderr, "[vision] GPU encoder: %s; using the CPU encoder for this picture\n", gerr.c_str());
                if (!cpu_fb_) {
                    cpu_fb_.reset(new VisionWeights);
                    if (!cpu_fb_->load(o_.file, err)) { cpu_fb_.reset(); return false; }
                }
                ok = vision_encode_cpu(*cpu_fb_, im, out, err, o_.threads);
            }
        }
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }

private:
    VisionRunOpts o_;
    VisionCfg cfg_;
    std::string backend_;
    std::unique_ptr<VisionWeights> cpu_;
    std::unique_ptr<VisionWeights> cpu_fb_;   // host weights of the CPU fallback of a GPU encoder (loaded on the first picture that needs it)
    std::unique_ptr<VisionGpu> gpu_;
    VisionGpuStats gpu_stats_;
    std::function<size_t(size_t)> release_fn_;
    std::function<size_t()> grow_fn_;
    std::function<bool()> all_res_fn_;
};

struct MmPrompt {
    std::vector<int> ids;              // the full prompt, placeholders expanded
    std::vector<float> emb;            // [n_picture_tokens, D] concatenated picture embeddings
    std::vector<int> row;              // per token: row of `emb` for a picture token, else -1
    MmPositions pos;
    std::vector<int> tokens;           // embeddings of each picture, in prompt order
    int D = 0;
};

// ids: the prompt with either the expanded runs or ONE <|image_pad|> per picture.  Encodes every picture (in prompt order = the order of o.images).
inline bool build_mm_prompt(VisionRun& vr, const VisionRunOpts& o, const std::vector<int>& ids_in, int D, MmPrompt& mp, std::string& err, bool log = true) {
    VisionCfg c = vr.cfg();
    if (o.max_pixels > 0) c.max_pixels = std::min<int64_t>(c.max_pixels, o.max_pixels);
    if (c.out_dim != D) { err = "vision output width " + std::to_string(c.out_dim) + " != model width " + std::to_string(D); return false; }
    std::vector<PreparedImage> ims(o.images.size());
    std::vector<int> tok;
    std::vector<std::pair<int, int>> grids;
    for (size_t i = 0; i < o.images.size(); ++i) {
        if (!vision_prepare_file(c, o.images[i], ims[i], err)) return false;
        tok.push_back(ims[i].tokens());
        grids.push_back({ims[i].gh, ims[i].gw});
        if (log && vr.backend() == "cpu" && ims[i].tokens() > 1000)   // measured on 12 threads (z440): 196 tokens 4 s, 2040 tokens 110 s
            std::printf("note: %s is a large picture (%d embeddings) for the CPU encoder; --vision-max-pixels N lowers the budget, --vision-device gpu needs 24 GB or more\n", o.images[i].c_str(), ims[i].tokens());
    }
    // one placeholder per picture (the chat template's <|vision_start|><|image_pad|><|vision_end|>): expand like the processor; a prompt that already carries the full runs is used as it is
    size_t pads = 0, runs = 0;
    bool all_single = true;
    for (size_t i = 0; i < ids_in.size(); ++i)
        if (ids_in[i] == c.image_token) {
            ++pads;
            if (i == 0 || ids_in[i - 1] != c.image_token) ++runs;
            else all_single = false;
        }
    bool need_expand = false;
    for (int t : tok) need_expand = need_expand || t != 1;
    if (runs == o.images.size() && pads == runs && all_single && need_expand) {
        if (!vision_expand_pads(c, ids_in, tok, o.newline_id, mp.ids, err)) return false;
    } else {
        mp.ids = ids_in;
    }
    if (!vision_mrope_positions(c, mp.ids, grids, mp.pos, err)) return false;
    mp.D = D;
    mp.tokens = tok;
    mp.row.assign(mp.ids.size(), -1);
    size_t total = 0;
    for (int t : tok) total += static_cast<size_t>(t);
    mp.emb.assign(total * D, 0.0f);
    size_t at = 0, k = 0;
    for (size_t i = 0; i < mp.ids.size();) {
        if (mp.ids[i] != c.image_token) { ++i; continue; }
        for (int j = 0; j < tok[k]; ++j) mp.row[i + static_cast<size_t>(j)] = static_cast<int>(at + static_cast<size_t>(j));
        std::vector<float> e;
        double ms = 0;
        if (!o.ref_dir.empty()) {
            std::string stem = o.images[k].substr(o.images[k].find_last_of("/\\") == std::string::npos ? 0 : o.images[k].find_last_of("/\\") + 1);
            stem = stem.substr(0, stem.find_last_of('.'));
            std::ifstream rf(o.ref_dir + "/" + stem + ".out.f32", std::ios::binary);
            e.resize(static_cast<size_t>(tok[k]) * D);
            if (!rf || !rf.read(reinterpret_cast<char*>(e.data()), static_cast<std::streamsize>(e.size() * 4))) { err = "cannot read the reference embeddings " + o.ref_dir + "/" + stem + ".out.f32"; return false; }
        } else if (!vr.encode(ims[k], e, err, &ms)) return false;
        if (static_cast<int>(e.size()) != tok[k] * D) { err = "encoder returned " + std::to_string(e.size() / D) + " rows, expected " + std::to_string(tok[k]); return false; }
        for (float v : e)
            if (!std::isfinite(v)) { err = "NaN / Inf in the picture embeddings of " + o.images[k]; return false; }
        std::copy(e.begin(), e.end(), mp.emb.begin() + static_cast<std::ptrdiff_t>(at * D));
        if (log) std::printf("picture %zu: %s -> %dx%d, %d embeddings, %s encoder %.0f ms\n", k + 1, o.images[k].c_str(), ims[k].w, ims[k].h, tok[k], vr.backend().c_str(), ms);
        at += static_cast<size_t>(tok[k]);
        i += static_cast<size_t>(tok[k]);
        ++k;
    }
    return true;
}

// prefill mp.ids in chunks through forward_mm; the logits of the last token go to `last`; afterwards the rope delta of the following text is set on the engine
// on_chunk(done, total) after every chunk (false: stop here, *cancelled = true and the rope delta stays unset); the engine state is then the partial prompt
inline bool prefill_mm(Ling32Engine& E, int chunk, const MmPrompt& mp, std::vector<float>* last, std::string& err, const std::function<bool(int, int)>& on_chunk = nullptr, bool* cancelled = nullptr) {
    const int D = mp.D, V = E.model().cfg.V, n_all = static_cast<int>(mp.ids.size());
    std::vector<float> emb;
    std::vector<uint8_t> flag;
    std::vector<int> mpos;
    for (int t0 = 0; t0 < n_all; t0 += chunk) {
        const int n = std::min(chunk, n_all - t0);
        emb.assign(static_cast<size_t>(n) * D, 0.0f);
        flag.assign(static_cast<size_t>(n), 0);
        mpos.resize(static_cast<size_t>(n) * 3);
        bool any = false;
        for (int i = 0; i < n; ++i) {
            const int r = mp.row[static_cast<size_t>(t0 + i)];
            if (r >= 0) {
                std::copy(mp.emb.begin() + static_cast<std::ptrdiff_t>(r) * D, mp.emb.begin() + static_cast<std::ptrdiff_t>(r + 1) * D, emb.begin() + static_cast<std::ptrdiff_t>(i) * D);
                flag[static_cast<size_t>(i)] = 1;
                any = true;
            }
            for (int a = 0; a < 3; ++a) mpos[static_cast<size_t>(i) * 3 + a] = mp.pos.p[a][static_cast<size_t>(t0 + i)];
        }
        Ling32Engine::MmChunk mm;
        mm.mpos = mpos.data();
        if (any) { mm.embeds = emb.data(); mm.is_embed = flag.data(); }
        const bool is_last = t0 + n >= n_all;
        std::vector<float> lg;
        if (!E.forward_mm(mp.ids.data() + t0, n, is_last ? 1 : 0, is_last ? &lg : nullptr, mm, err)) return false;
        if (is_last && last) last->assign(lg.end() - V, lg.end());
        if (on_chunk && !on_chunk(t0 + n, n_all) && !is_last) {
            if (cancelled) *cancelled = true;
            return true;
        }
    }
    E.set_rope_delta(mp.pos.delta);
    return true;
}

// Batch of picture prompts in ONE engine process (the model is loaded once).  One line per run:  tag;ids_file;backend;image[,image...];gen
//   backend: cpu | gpu | none (text only); ids_file: comma separated token ids (one <|image_pad|> per picture, or the full runs); greedy decoding, stops on 156895 / 156892.
// Prints  RUN <tag> ... GEN: ids  lines.  A GPU encoder object lives for the whole batch (like in a server), so its idle unload can happen between runs.
inline int run_mm_batch(Ling32Engine& E, const std::string& batch_file, const VisionRunOpts& base, int chunk, int D, std::string& err) {
    std::ifstream bf(batch_file);
    if (!bf) { err = "cannot open " + batch_file; return 1; }
    const int V = E.model().cfg.V;
    std::string line;
    std::unique_ptr<VisionRun> gpu_run;
    while (std::getline(bf, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> f;
        std::stringstream ls(line);
        for (std::string t; std::getline(ls, t, ';');) f.push_back(t);
        if (f.size() < 5) { err = "bad batch line: " + line; return 1; }
        const std::string tag = f[0];
        VisionRunOpts vo = base;
        vo.backend = f[2];
        if (vo.backend.rfind("ref:", 0) == 0) { vo.ref_dir = vo.backend.substr(4); vo.backend = "cpu"; }   // backend "ref:DIR": float64 reference embeddings from DIR (the CPU object only supplies the config)
        vo.images.clear();
        for (std::stringstream is(f[3]); is.good();) { std::string t; std::getline(is, t, ','); if (!t.empty()) vo.images.push_back(t); }
        const int gen = std::atoi(f[4].c_str());
        std::vector<int> ids;
        {
            std::ifstream idf(f[1]);
            std::string t;
            while (std::getline(idf, t, ',')) ids.push_back(std::atoi(t.c_str()));
        }
        if (ids.empty()) { err = "no ids in " + f[1]; return 1; }
        E.reset();
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> last;
        MmPrompt mp;
        double t_vis = 0;
        if (vo.backend == "none") {
            mp.ids = ids;
            for (size_t t = 0; t < ids.size(); t += static_cast<size_t>(chunk)) {
                const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk), ids.size() - t));
                const bool is_last = t + static_cast<size_t>(n) >= ids.size();
                std::vector<float> lg;
                if (!E.forward(ids.data() + t, n, is_last ? 1 : 0, is_last ? &lg : nullptr, err)) return 1;
                if (is_last) last.assign(lg.end() - V, lg.end());
            }
        } else {
            // the CPU encoder object is cheap to recreate (the host weights are read once per run: 0.6 s); the GPU one is kept so that its idle clock runs across the runs
            std::unique_ptr<VisionRun> cpu_run;
            VisionRun* vr = nullptr;
            if (vo.backend == "gpu") {
                if (!gpu_run) { gpu_run.reset(new VisionRun(vo)); if (!gpu_run->init(err)) return 1; }
                vr = gpu_run.get();
            } else {
                cpu_run.reset(new VisionRun(vo));
                if (!cpu_run->init(err)) return 1;
                vr = cpu_run.get();
            }
            if (!build_mm_prompt(*vr, vo, ids, D, mp, err, false)) return 1;
            if (f.size() >= 6 && std::atof(f[5].c_str()) > 0) {
                // test knob: relative noise on every picture embedding value (seed in field 7); shows how far the greedy text moves for a perturbation of the size of the encoders' difference
                const float eps = static_cast<float>(std::atof(f[5].c_str()));
                uint64_t s = f.size() >= 7 ? std::strtoull(f[6].c_str(), nullptr, 10) * 2654435761ull + 12345ull : 12345ull;
                for (float& v : mp.emb) {
                    s = s * 6364136223846793005ull + 1442695040888963407ull;
                    v *= 1.0f + eps * (static_cast<float>(s >> 40) / 8388608.0f - 1.0f);
                }
            }
            t_vis = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("RUN %s: %zu pictures, encoder %s, %zu prompt tokens, pictures ready in %.2f s\n", tag.c_str(), vo.images.size(), vr->backend().c_str(), mp.ids.size(), t_vis);
            if (!prefill_mm(E, chunk, mp, &last, err)) return 1;
        }
        const double t_pre = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::vector<int> out;
        std::vector<float> margin;   // top-1 minus top-2 logit of every generated step: a divergence between two encoders at a step with a tiny margin is a rounding near-tie
        const auto td = std::chrono::steady_clock::now();
        for (int i = 0; i < gen; ++i) {
            const int next = static_cast<int>(std::max_element(last.begin(), last.end()) - last.begin());
            float second = -INFINITY;
            for (int v = 0; v < V; ++v)
                if (v != next && last[static_cast<size_t>(v)] > second) second = last[static_cast<size_t>(v)];
            margin.push_back(last[static_cast<size_t>(next)] - second);
            out.push_back(next);
            if (next == 156895 || next == 156892) break;
            if (!E.forward(&next, 1, 1, &last, err)) return 1;
        }
        const double t_gen = std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
        bool bad = false;
        for (float v : last) bad = bad || !std::isfinite(v);
        std::printf("RUN %s: prompt %zu tokens, ready+prefill %.2f s, generated %zu tokens in %.2f s (%.1f tok/s)%s\nGEN %s:", tag.c_str(), mp.ids.size(), t_pre, out.size(), t_gen, out.size() / std::max(1e-9, t_gen),
                    bad ? "  NaN/Inf IN LOGITS" : "", tag.c_str());
        for (int t : out) std::printf(" %d", t);
        std::printf("\nMARGIN %s:", tag.c_str());
        for (float m : margin) std::printf(" %.4f", m);
        std::printf("\n");
        std::fflush(stdout);
    }
    if (gpu_run) {   // memory behaviour of the GPU encoder after the last picture: the idle unload
        size_t f0 = 0, t0m = 0, f1 = 0;
        cudaMemGetInfo(&f0, &t0m);
        std::printf("VISION GPU encoder: %s, %.0f MiB held by it, device free %.0f MiB; waiting for the idle unload (%.0f s configured)\n", gpu_run->gpu()->loaded() ? "loaded" : "unloaded",
                    gpu_run->gpu()->device_bytes() / 1048576.0, f0 / 1048576.0, base.idle_s);
        const auto th = std::chrono::steady_clock::now();
        while (gpu_run->gpu()->loaded() && std::chrono::duration<double>(std::chrono::steady_clock::now() - th).count() < base.idle_s + 30) std::this_thread::sleep_for(std::chrono::milliseconds(500));
        cudaMemGetInfo(&f1, &t0m);
        std::printf("VISION GPU encoder: %s after %.1f s idle (unload count %d), device free %.0f MiB (%+.0f MiB)\n", gpu_run->gpu()->loaded() ? "STILL LOADED" : "unloaded",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - th).count(), gpu_run->gpu()->unload_count(), f1 / 1048576.0, (static_cast<double>(f1) - static_cast<double>(f0)) / 1048576.0);
    }
    return 0;
}

}  // namespace strata::ling32
