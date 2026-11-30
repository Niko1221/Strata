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
#include <memory>
#include <string>
#include <vector>

namespace strata::ling32 {

class VisionRun {
public:
    explicit VisionRun(const VisionRunOpts& o) : o_(o) {}
    const VisionCfg& cfg() const { return cfg_; }
    // "cpu" or "gpu": the backend that encode() uses
    std::string backend() const { return backend_; }
    VisionGpu* gpu() { return gpu_.get(); }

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
        }
        return true;
    }

    bool encode(const PreparedImage& im, std::vector<float>& out, std::string& err, double* ms = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = cpu_ ? vision_encode_cpu(*cpu_, im, out, err, o_.threads) : gpu_->encode(im, out, err);
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }

private:
    VisionRunOpts o_;
    VisionCfg cfg_;
    std::string backend_;
    std::unique_ptr<VisionWeights> cpu_;
    std::unique_ptr<VisionGpu> gpu_;
};

struct MmPrompt {
    std::vector<int> ids;              // the full prompt, placeholders expanded
    std::vector<float> emb;            // [n_picture_tokens, D] concatenated picture embeddings
    std::vector<int> row;              // per token: row of `emb` for a picture token, else -1
    MmPositions pos;
    int D = 0;
};

// ids: the prompt with either the expanded runs or ONE <|image_pad|> per picture.  Encodes every picture (in prompt order = the order of o.images).
inline bool build_mm_prompt(VisionRun& vr, const VisionRunOpts& o, const std::vector<int>& ids_in, int D, MmPrompt& mp, std::string& err, bool log = true) {
    const VisionCfg& c = vr.cfg();
    if (c.out_dim != D) { err = "vision output width " + std::to_string(c.out_dim) + " != model width " + std::to_string(D); return false; }
    std::vector<PreparedImage> ims(o.images.size());
    std::vector<int> tok;
    std::vector<std::pair<int, int>> grids;
    for (size_t i = 0; i < o.images.size(); ++i) {
        if (!vision_prepare_file(c, o.images[i], ims[i], err)) return false;
        tok.push_back(ims[i].tokens());
        grids.push_back({ims[i].gh, ims[i].gw});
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
        if (!vr.encode(ims[k], e, err, &ms)) return false;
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
inline bool prefill_mm(Ling32Engine& E, int chunk, const MmPrompt& mp, std::vector<float>* last, std::string& err) {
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
    }
    E.set_rope_delta(mp.pos.delta);
    return true;
}

}  // namespace strata::ling32
