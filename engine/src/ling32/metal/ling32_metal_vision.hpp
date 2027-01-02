// ling32_metal_vision.hpp - picture input of the Metal engine: the CPU encoder of ling32_vision.cpp (portable C++; the Mac has no GPU encoder), the prompt side (encode every picture,
// expand the placeholders, M-RoPE positions) and the chunked prefill through Engine::forward_mm.  The same flow and the same arithmetic as ling32_vision_run.hpp of the CUDA / HIP engine,
// without its GPU encoder.  Header only (included by ling32_metal_serve.hpp and ling32_metal_main.cpp).
#pragma once

#include "ling32_metal_vision_gpu.hpp"
#include "strata/ling32/ling32_vision.hpp"

#include <algorithm>
#include <memory>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace l32m_vis {

using strata::ling32::MmPositions;
using strata::ling32::PreparedImage;
using strata::ling32::VisionCfg;
using strata::ling32::VisionRunOpts;
using strata::ling32::VisionWeights;

// the picture part of one engine call (Engine::forward_mm): the tokens with is_embed[t] != 0 take the row embeds[t * D .. +D) instead of the embedding of their id, and, when mpos is
// given, the MLA layers rotate with the (T, H, W) positions mpos[t * 3 .. +3) instead of the cache row (the cache row and the causal order stay the token order)
struct MmChunk {
    const float* embeds = nullptr;
    const uint8_t* is_embed = nullptr;
    const int* mpos = nullptr;
};

// The picture encoder object: the Metal GPU encoder (ling32_metal_vision_gpu.hpp) when a Metal context is given and the backend is auto or gpu, else the CPU encoder; a GPU encoder that cannot run
// a picture (memory, a kernel that does not compile) falls back to the CPU one for that picture, with one log line.
class VisionRun {
public:
    explicit VisionRun(const VisionRunOpts& o, mtl::Context* cx = nullptr, const std::string& kernel_dir = "") : o_(o), cx_(cx), kdir_(kernel_dir) {}
    const VisionCfg& cfg() const { return cfg_; }
    std::string backend() const { return backend_; }   // "cpu" or "gpu"
    bool init(std::string& err) {
        if (o_.file.empty()) { err = "pictures need --vision FILE (Ling-3.2-Air-Vision.strata)"; return false; }
        if (o_.backend != "auto" && o_.backend != "cpu" && o_.backend != "gpu") { err = "--vision-device must be auto, cpu or gpu"; return false; }
        backend_ = (o_.backend == "cpu" || !cx_) ? "cpu" : "gpu";
        if (o_.backend == "gpu" && !cx_) std::fprintf(stderr, "[vision] --vision-device gpu: no Metal context here, using the CPU encoder\n");
        if (!w_.load(o_.file, err)) return false;   // the config; the CPU weights stay only when the CPU encoder is the one in use (a fallback reloads them)
        cfg_ = w_.c;
        if (backend_ == "gpu") {
            gpu_.reset(new VisionGpu(*cx_, o_.file, kdir_));
            w_ = VisionWeights{};
            w_.c = cfg_;
        }
        return true;
    }
    VisionGpu* gpu() { return gpu_.get(); }
    void force_cpu(bool v) { force_cpu_ = v; }   // tests: use the CPU encoder although the GPU one exists
    bool encode(const PreparedImage& im, std::vector<float>& out, std::string& err, double* ms = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = false;
        if (gpu_ && !force_cpu_) {
            std::string gerr;
            ok = gpu_->encode(im, out, gerr);
            if (!ok) std::fprintf(stderr, "[vision] Metal encoder: %s; using the CPU encoder for this picture\n", gerr.c_str());
        }
        if (!ok) {
            if (w_.blk.empty() && !w_.load(o_.file, err)) return false;
            ok = strata::ling32::vision_encode_cpu(w_, im, out, err, o_.threads);
        }
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }

private:
    VisionRunOpts o_;
    mtl::Context* cx_;
    bool force_cpu_ = false;
    std::string kdir_, backend_ = "cpu";
    VisionCfg cfg_;
    VisionWeights w_;
    std::unique_ptr<VisionGpu> gpu_;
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
    using namespace strata::ling32;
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
        if (log && ims[i].tokens() > 1000)
            std::printf("note: %s is a large picture (%d embeddings) for the CPU encoder; --vision-max-pixels N lowers the budget\n", o.images[i].c_str(), ims[i].tokens());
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
        if (k >= tok.size()) { err = "more image placeholders than pictures"; return false; }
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

// Prefill mp.ids in chunks through E.forward_mm (the logits of the last token are left in E.logits_row(0)); afterwards the rope delta of the following text is set on the engine.
// on_chunk(done, total) after every chunk (false: stop here, *cancelled = true and the rope delta stays unset); the engine state is then the partial prompt.
template <class EngineT>
inline bool prefill_mm(EngineT& E, int chunk, const MmPrompt& mp, std::string& err, const std::function<bool(int, int)>& on_chunk = nullptr, bool* cancelled = nullptr) {
    const int D = mp.D, n_all = static_cast<int>(mp.ids.size());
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
        MmChunk mm;
        mm.mpos = mpos.data();
        if (any) { mm.embeds = emb.data(); mm.is_embed = flag.data(); }
        const bool is_last = t0 + n >= n_all;
        if (!E.forward_mm(mp.ids.data() + t0, n, is_last ? 1 : 0, mm, err)) return false;
        if (on_chunk && !on_chunk(t0 + n, n_all) && !is_last) {
            if (cancelled) *cancelled = true;
            return true;
        }
    }
    E.set_rope_delta(mp.pos.delta);
    return true;
}

}  // namespace l32m_vis
